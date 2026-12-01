"""150M FP32 특징으로 예측기 학습 후 FP32/FP16 test 평가."""
import hashlib
import json
import os
import pickle
import socket
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import lmdb
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, EsmModel

root = Path(__file__).resolve().parent.parent
model_dir = root/'models/esm2-150m'
model_file = model_dir/'model.safetensors'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
model_hash=sha(model_file)
if model_hash!='832acb560f843744f4d1f04b1163aa810d6e971b2eb496f24f2c67bd27b0f984':
    raise RuntimeError('NPU에서 확인한 150M 모델 해시와 다릅니다.')
if not torch.cuda.is_available():raise SystemExit('GPU 사용 불가')
torch.manual_seed(0)
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
stamp=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
out=root/'results/v1/esm2-150m'/('gpu-full-'+stamp)
out.mkdir(parents=True,exist_ok=False)
source=json.loads((root/'results/v1/esm2-150m/model-source.json').read_text())
plan={
 'run_id':out.name,'started_utc':datetime.now(timezone.utc).isoformat(),
 'model_source':source,'model_sha256':model_hash,'script_sha256':sha(Path(__file__)),
 'host':socket.gethostname(),'gpu':torch.cuda.get_device_name(0),
 'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
 'versions':{k:version(k) for k in ['torch','transformers','numpy','scipy','scikit-learn']},
 'batch':8,'length':256,'pooling':'host FP32 hidden residue mean, final float64',
 'alphas':[.01,.1,1.,10.,100.,1000.],
 'selection':'highest valid Spearman; exact ties choose earlier alpha',
 'fit':'train only; no train+valid refit','primary_quality':'Spearman',
 'secondary_quality':['MAE','RMSE'],'test_precisions':['fp32','fp16'],
 'precision_mode':'explicit model dtype, no autocast, TF32 disabled',
 'scope':'frozen feature extraction plus Ridge; no ESM fine tuning',
}
(out/'plan.json').write_text(json.dumps(plan,indent=2))
(out/'packages.txt').write_text(subprocess.check_output(['python','-m','pip','freeze'],text=True))
print('실행 폴더:',out,flush=True)
tokenizer=AutoTokenizer.from_pretrained(model_dir)
dataset_hashes={}

def extract(model,split,precision):
    path=root/'datasets/fluorescence'/f'fluorescence_{split}.lmdb'
    dataset_hashes[split]=sha(path/'data.mdb')
    env=lmdb.open(str(path),readonly=True,lock=False,readahead=False)
    with env.begin() as txn:
        count=pickle.loads(txn.get(b'num_examples'))
        items=[pickle.loads(txn.get(str(i).encode())) for i in range(count)]
    env.close()
    ys=np.asarray([float(x['log_fluorescence'][0]) for x in items],dtype=np.float64)
    vectors=[]
    directory=out/f'{precision}-{split}-chunks'
    directory.mkdir()
    with torch.inference_mode():
        for start in range(0,count,512):
            stop=min(start+512,count)
            chunk=[]
            for i in range(start,stop,8):
                end=min(i+8,stop)
                inputs=tokenizer([x['primary'] for x in items[i:end]],padding='max_length',
                    max_length=256,truncation=False,return_special_tokens_mask=True,return_tensors='pt')
                if inputs['input_ids'].shape[1]!=256:raise RuntimeError('길이 확인 필요')
                mask=(inputs['attention_mask'].bool() & ~inputs.pop('special_tokens_mask').bool()).numpy()
                gpu_inputs={k:v.to('cuda') for k,v in inputs.items()}
                hidden=model(**gpu_inputs).last_hidden_state.float().cpu().numpy()
                if not np.isfinite(hidden).all():raise RuntimeError(f'{precision}/{split}/{i}: 비정상 hidden')
                embedding=((hidden*mask[...,None]).sum(axis=1)/mask.sum(axis=1,keepdims=True)).astype(np.float64)
                chunk.append(embedding)
            chunk=np.concatenate(chunk)
            np.savez_compressed(directory/f'{start:06d}.npz',embeddings=chunk,
                 targets=ys[start:stop],indices=np.arange(start,stop))
            vectors.append(chunk)
            print(f'{precision} {split}: {stop}/{count}',flush=True)
    return np.concatenate(vectors),ys

model=EsmModel.from_pretrained(model_dir,add_pooling_layer=False).eval().to('cuda',dtype=torch.float32)
if model.config.hidden_size!=640:raise RuntimeError('150M 차원 확인 필요')
x_train,y_train=extract(model,'train','fp32')
x_valid,y_valid=extract(model,'valid','fp32')
choices=[]
best_score=-float('inf');best=None
for alpha in plan['alphas']:
    predictor=make_pipeline(StandardScaler(),Ridge(alpha=alpha,solver='svd'))
    predictor.fit(x_train,y_train)
    score=float(spearmanr(y_valid,predictor.predict(x_valid)).statistic)
    if not np.isfinite(score):raise RuntimeError('valid Spearman 비정상')
    choices.append({'alpha':alpha,'valid_spearman':score})
    print('alpha:',alpha,'valid Spearman:',score,flush=True)
    if score>best_score:
        best_score=score;best=predictor;best_alpha=alpha
with (out/'ridge.pkl').open('wb') as f:pickle.dump(best,f)
(out/'selection.json').write_text(json.dumps({'choices':choices,'selected_alpha':best_alpha},indent=2))
print('예측기 고정, 선택 alpha:',best_alpha,flush=True)
del x_train,x_valid

metrics={}
def evaluate(x,y,precision):
    pred=best.predict(x)
    if not np.isfinite(pred).all():raise RuntimeError('비정상 예측')
    delta=pred-y
    r={'spearman':float(spearmanr(y,pred).statistic),
       'mae':float(np.abs(delta).mean()),'rmse':float(np.sqrt(np.mean(delta**2))),
       'samples':len(y),'batch':8,'last_batch_size':len(y)%8 or 8,
       'predictor_sha256':sha(out/'ridge.pkl')}
    np.savez_compressed(out/f'gpu-{precision}-b8-predictions.npz',indices=np.arange(len(y)),
                         targets=y,predictions=pred,embeddings=x)
    metrics[precision]=r
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(precision,json.dumps(r,indent=2),flush=True)
x_test,y_test=extract(model,'test','fp32')
evaluate(x_test,y_test,'fp32')
del model,x_test
torch.cuda.empty_cache()
model=EsmModel.from_pretrained(model_dir,add_pooling_layer=False).eval().to('cuda',dtype=torch.float16)
x_test,y_test=extract(model,'test','fp16')
evaluate(x_test,y_test,'fp16')
metrics['mean_target_baseline']={
 'mae':float(np.abs(y_test-y_train.mean()).mean()),
 'rmse':float(np.sqrt(np.mean((y_test-y_train.mean())**2)))}
(out/'metrics.json').write_text(json.dumps(metrics,indent=2))
plan['dataset_sha256']=dataset_hashes
plan['finished_utc']=datetime.now(timezone.utc).isoformat()
plan['predictor_sha256']=sha(out/'ridge.pkl')
(out/'manifest.json').write_text(json.dumps(plan,indent=2))
print('=== 150M GPU 완료 ===',flush=True)
print(json.dumps(metrics,indent=2),flush=True)
print('결과 폴더:',out,flush=True)
