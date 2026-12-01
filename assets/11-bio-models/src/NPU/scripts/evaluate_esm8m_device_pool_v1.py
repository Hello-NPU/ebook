"""장치 내 풀링 artifact의 전체 test 품질을 기존 NPU B8과 비교합니다."""
import hashlib
import json
import pickle
import subprocess
from datetime import datetime
from pathlib import Path
import lmdb
import numpy as np
import torch
import rebel
from scipy.stats import spearmanr
from transformers import AutoTokenizer

root=Path(__file__).resolve().parent.parent
artifact=root/'compiled/esm2-8m-b8-l256-device-pool-v1.rbln'
artifact_hash=hashlib.sha256(artifact.read_bytes()).hexdigest()
if artifact_hash!='4839f381d39bab607ed383b264a92412a29a9e41b81c78bc98a3e168cfc0bc4c':
 raise RuntimeError('소표본에서 검증한 풀링 artifact와 다릅니다.')
state=json.loads(subprocess.check_output(['rbln-stat','-j'],text=True))
if state.get('contexts'):raise SystemExit('다른 NPU 작업인지 확인하세요.')
with (root/'results/esm2-8m-ridge.pkl').open('rb') as f:predictor=pickle.load(f)
with np.load(root/'results/esm2-8m-npu-b8-test-predictions.npz',allow_pickle=False) as d:
 old_targets=d['targets'].copy();old_pred=d['predictions'].copy()
env=lmdb.open(str(root/'datasets/fluorescence/fluorescence_test.lmdb'),readonly=True,lock=False,readahead=False)
with env.begin() as txn:
 count=pickle.loads(txn.get(b'num_examples'))
 items=[pickle.loads(txn.get(str(i).encode())) for i in range(count)]
env.close()
targets=np.array([float(x['log_fluorescence'][0]) for x in items],dtype=np.float64)
if not np.array_equal(targets,old_targets):raise RuntimeError('기존 NPU 정답 순서와 불일치')
out=root/'results/v1'/('esm2-8m-device-pool-full-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
out.mkdir(parents=True,exist_ok=False)
(out/'chunks').mkdir()
(out/'plan.json').write_text(json.dumps({
 'artifact_sha256':artifact_hash,'evaluation':'frozen original 8M Ridge; no refit',
 'metrics':['Spearman','MAE','RMSE','prediction difference vs old NPU B8'],
 'interpretation':'exploratory; no equivalence margin prespecified',
 'last_batch':'duplicate final sequence to B8; discard filler outputs',
},indent=2))
torch.set_num_threads(4)
tok=AutoTokenizer.from_pretrained(root/'models/esm2-8m')
runtime=rebel.Runtime(str(artifact),tensor_type='pt')
vectors=[]
with torch.inference_mode():
 for start in range(0,count,512):
  stop=min(start+512,count);chunk=[]
  for i in range(start,stop,8):
   actual=min(8,stop-i)
   sequences=[x['primary'] for x in items[i:i+actual]]
   sequences += [sequences[-1]]*(8-actual)
   tokens=tok(sequences,padding='max_length',max_length=256,truncation=False,
              return_special_tokens_mask=True,return_tensors='pt')
   mask=(tokens['attention_mask'].bool() & ~tokens['special_tokens_mask'].bool()).float()
   result=runtime(tokens['input_ids'],tokens['attention_mask'],mask)
   if isinstance(result,(list,tuple)):result=result[0]
   result=torch.as_tensor(result).detach().cpu().float().numpy()
   if result.shape!=(8,320) or not np.isfinite(result).all():raise RuntimeError(f'출력 확인 필요:{i}')
   chunk.append(result[:actual].astype(np.float64))
  chunk=np.concatenate(chunk)
  np.savez_compressed(out/'chunks'/f'{start:06d}.npz',embeddings=chunk,
                      indices=np.arange(start,stop),targets=targets[start:stop])
  vectors.append(chunk)
  print(f'장치 풀링: {stop}/{count}',flush=True)
x=np.concatenate(vectors);pred=predictor.predict(x)
if not np.isfinite(pred).all():raise RuntimeError('예측 비정상')
def metrics(p):
 e=p-targets
 return {'spearman':float(spearmanr(targets,p).statistic),'mae':float(np.abs(e).mean()),
         'rmse':float(np.sqrt(np.mean(e**2)))}
new,old=metrics(pred),metrics(old_pred)
r={'model':'esm2-8m','samples':count,'batch':8,'length':256,
   'device_pool':new,'previous_npu_host_pool':old,
   'device_minus_host':{k:new[k]-old[k] for k in new},
   'prediction_mae_vs_old':float(np.abs(pred-old_pred).mean()),
   'prediction_max_difference_vs_old':float(np.abs(pred-old_pred).max()),
   'artifact_sha256':artifact_hash,
   'predictor_sha256':hashlib.sha256((root/'results/esm2-8m-ridge.pkl').read_bytes()).hexdigest(),
   'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
np.savez_compressed(out/'predictions.npz',indices=np.arange(count),targets=targets,
                    predictions=pred,embeddings=x)
(out/'metrics.json').write_text(json.dumps(r,indent=2))
print(json.dumps(r,indent=2),flush=True)
print('결과 폴더:',out,flush=True)
