"""150M NPU B8 전체 test: GPU에서 학습한 고정 Ridge로 평가."""
import hashlib
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
import lmdb
import numpy as np
import rebel
import torch
from scipy.stats import spearmanr

root=Path(__file__).resolve().parent.parent
reference_dir=root/'results/v1/esm2-150m/gpu-reference-20261116-235009-288102'
manifest=json.loads((reference_dir/'manifest.json').read_text())
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
if sha(root/'models/esm2-150m/model.safetensors')!=manifest['model_sha256']:
 raise RuntimeError('모델 해시 불일치')
predictor_path=reference_dir/'ridge.pkl'
if sha(predictor_path)!=manifest['predictor_sha256']:
 raise RuntimeError('예측기 해시 불일치')
data_path=root/'datasets/fluorescence/fluorescence_test.lmdb'
if sha(data_path/'data.mdb')!=manifest['dataset_sha256']['test']:
 raise RuntimeError('GPU와 test 데이터 해시가 다릅니다.')
with predictor_path.open('rb') as f:predictor=pickle.load(f)
with np.load(reference_dir/'gpu-fp32-b8-predictions.npz',allow_pickle=False) as d:
 gpu_targets=d['targets'].copy();gpu_pred=d['predictions'].copy()
 gpu_indices=d['indices'].copy()
 check=predictor.predict(d['embeddings'])
environment_difference=float(np.max(np.abs(check-gpu_pred)))
if environment_difference>1e-8:
 raise RuntimeError(f'예측기 환경 차이 확인 필요: {environment_difference}')

env=lmdb.open(str(data_path),readonly=True,lock=False,readahead=False)
with env.begin() as txn:
 count=pickle.loads(txn.get(b'num_examples'))
 items=[pickle.loads(txn.get(str(i).encode())) for i in range(count)]
env.close()
targets=np.array([float(x['log_fluorescence'][0]) for x in items],dtype=np.float64)
indices=np.arange(count)
if not np.array_equal(indices,gpu_indices) or not np.array_equal(targets,gpu_targets):
 raise RuntimeError('GPU와 test 순서 또는 정답 불일치')

# tokenizer는 모델을 GPU에서 저장한 동일 로컬 파일을 사용합니다.
from transformers import AutoTokenizer
tokenizer=AutoTokenizer.from_pretrained(root/'models/esm2-150m')
artifact=root/'compiled/esm2-150m-b8-l256.rbln'
artifact_hash=sha(artifact)
check_meta=json.loads((root/'results/v1/esm2-150m/npu-check.json').read_text())
if artifact_hash!=check_meta['artifact_sha256']:
 raise RuntimeError('32개 검증 때와 artifact가 다릅니다.')
state=json.loads(__import__('subprocess').check_output(['rbln-stat','-j'],text=True))
if state.get('contexts'):
 raise SystemExit('NPU context가 있습니다. 다른 작업인지 확인하세요.')
stamp=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
out=root/'results/v1/esm2-150m'/('npu-full-'+stamp)
out.mkdir(parents=True,exist_ok=False)
(out/'chunks').mkdir()
torch.set_num_threads(4)
runtime=rebel.Runtime(str(artifact),tensor_type='pt')
vectors=[]
with torch.inference_mode():
 for start in range(0,count,512):
  stop=min(start+512,count)
  chunk=[]
  for i in range(start,stop,8):
   actual=min(8,stop-i)
   sequences=[x['primary'] for x in items[i:i+actual]]
   sequences += [sequences[-1]]*(8-actual)
   tokens=tokenizer(sequences,padding='max_length',max_length=256,
       truncation=False,return_special_tokens_mask=True,return_tensors='pt')
   mask=(tokens['attention_mask'].bool() & ~tokens.pop('special_tokens_mask').bool()).numpy()
   output=runtime(tokens['input_ids'],tokens['attention_mask'])
   if isinstance(output,(tuple,list)):output=output[0]
   hidden=torch.as_tensor(output).detach().float().cpu().numpy()
   if hidden.shape!=(8,256,640) or not np.isfinite(hidden).all():
    raise RuntimeError(f'출력 확인 필요: 위치{i}')
   emb=((hidden*mask[...,None]).sum(axis=1)/mask.sum(axis=1,keepdims=True)).astype(np.float64)
   chunk.append(emb[:actual])
  chunk=np.concatenate(chunk)
  np.savez_compressed(out/'chunks'/f'{start:06d}.npz',indices=indices[start:stop],
       embeddings=chunk,targets=targets[start:stop])
  vectors.append(chunk)
  print(f'150M NPU B8: {stop}/{count}',flush=True)
embeddings=np.concatenate(vectors)
pred=predictor.predict(embeddings)
if not np.isfinite(pred).all():raise RuntimeError('비정상 예측')
error=pred-targets
result={'model':'esm2-150m','device':'npu','batch':8,'samples':count,'length':256,
 'spearman':float(spearmanr(targets,pred).statistic),'mae':float(np.abs(error).mean()),
 'rmse':float(np.sqrt(np.mean(error**2))),
 'predictor_environment_max_difference':environment_difference,
 'prediction_mae_vs_gpu_fp32':float(np.abs(pred-gpu_pred).mean()),
 'delta_spearman_vs_gpu_fp32':float(spearmanr(targets,pred).statistic-spearmanr(targets,gpu_pred).statistic),
 'artifact_sha256':artifact_hash,'predictor_sha256':sha(predictor_path),
 'model_sha256':manifest['model_sha256'],'script_sha256':sha(Path(__file__)),
 'internal_compute_precision':'unverified',
 'last_batch':'repeat final sequence to B8; discard padded results',
 'gpu_last_batch':'GPU reference used final batch1',
 'finished_utc':datetime.now(timezone.utc).isoformat()}
with np.load(reference_dir/'gpu-fp16-b8-predictions.npz',allow_pickle=False) as d:
 if not np.array_equal(d['indices'],indices) or not np.array_equal(d['targets'],targets):
  raise RuntimeError('FP16 기준 순서 불일치')
 result['prediction_mae_vs_gpu_fp16']=float(np.abs(pred-d['predictions']).mean())
 result['delta_spearman_vs_gpu_fp16']=float(spearmanr(targets,pred).statistic-spearmanr(targets,d['predictions']).statistic)
np.savez_compressed(out/'npu-b8-predictions.npz',indices=indices,targets=targets,
                    predictions=pred,embeddings=embeddings)
(out/'metrics.json').write_text(json.dumps(result,indent=2))
print('=== 150M NPU 전체 평가 완료 ===',flush=True)
print(json.dumps(result,indent=2),flush=True)
print('결과 폴더:',out,flush=True)
