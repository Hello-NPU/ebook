"""저장 예측의 정렬 점검, 후보 선정 및 주 비교 paired bootstrap."""
import argparse
import hashlib
import json
import math
import pickle
from datetime import datetime
from pathlib import Path
import lmdb
import numpy as np
from scipy.stats import spearmanr

root = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser()
parser.add_argument('--model', choices=['35m','150m'], required=True)
args = parser.parse_args()
model = 'esm2-' + args.model
runs = {
 '35m': ('gpu-reference-20261116-232821-406227','npu-full-20261116-233717-796194'),
 '150m': ('gpu-reference-20261116-235009-288102','npu-full-20261117-000812-979545'),
}
gpu_run,npu_run = runs[args.model]
base = root/'results/v1'/model
gpu_dir,npu_dir = base/gpu_run,base/npu_run
# 모델과 예측기가 같은 비교인지 확인합니다.
gpu_meta = json.loads((gpu_dir/'manifest.json').read_text())
npu_meta = json.loads((npu_dir/'metrics.json').read_text())
for key in ['model_sha256','predictor_sha256']:
 if gpu_meta[key] != npu_meta[key]:
  raise RuntimeError(f'{key}: GPU/NPU 기록 불일치')
if gpu_meta['dataset_sha256']['test'] != hashlib.sha256((root/'datasets/fluorescence/fluorescence_test.lmdb/data.mdb').read_bytes()).hexdigest():
 raise RuntimeError('test 데이터 해시 불일치')
out = base/('candidates-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
out.mkdir(parents=True,exist_ok=False)
paths = {
 'gpu_fp32_b8':gpu_dir/'gpu-fp32-b8-predictions.npz',
 'gpu_fp16_b8':gpu_dir/'gpu-fp16-b8-predictions.npz',
 'npu_b8':npu_dir/'npu-b8-predictions.npz',
}
env = lmdb.open(str(root/'datasets/fluorescence/fluorescence_test.lmdb'),
                readonly=True,lock=False,readahead=False)
with env.begin() as txn:
 n=pickle.loads(txn.get(b'num_examples'))
 targets=np.array([float(pickle.loads(txn.get(str(i).encode()))['log_fluorescence'][0])
                   for i in range(n)],dtype=np.float64)
env.close()
idx=np.arange(n,dtype=np.int64)
predictions={}
metadata={}
for name,path in paths.items():
 if not path.is_file():raise FileNotFoundError(path)
 with np.load(path,allow_pickle=False) as data:
  y=data['targets'].astype(np.float64)
  pred=data['predictions'].astype(np.float64)
  if y.shape!=(n,) or pred.shape!=(n,):raise RuntimeError(f'{name}: 크기 불일치')
  if not np.isfinite(y).all() or not np.isfinite(pred).all():raise RuntimeError(f'{name}: 비정상 값')
  if 'indices' in data.files:
   ids=data['indices']
   if ids.shape!=(n,) or not np.issubdtype(ids.dtype,np.integer):raise RuntimeError('index 형식 확인 필요')
   order=np.argsort(ids)
   if not np.array_equal(ids[order],idx):raise RuntimeError('index 중복 또는 누락')
   y,pred=y[order],pred[order]
   alignment='explicit indices'
  else:
   alignment='positional; relies on original sequential extraction code'
  if not np.array_equal(y,targets):raise RuntimeError(f'{name}: 원본 LMDB 정답 순서와 불일치')
 predictions[name]=pred
 metadata[name]={'source':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                 'alignment':alignment,'targets_match_lmdb':True}
 np.savez_compressed(out/(name+'-aligned.npz'),indices=idx,targets=targets,predictions=pred)
print('정답 순서 대조 통과:',n,'개',flush=True)

# 동점은 index 오름차순입니다.
def selected(pred,k):return np.lexsort((idx,-pred))[:k]
anchor='gpu_fp32_b8'
primary_reference='gpu_fp16_b8'
quality={}
rows=[]
for name,pred in predictions.items():
 error=pred-targets
 quality[name]={'spearman':float(spearmanr(targets,pred).statistic),
                'mae':float(np.abs(error).mean()),'rmse':float(np.sqrt(np.mean(error**2)))}
 for fraction in (.01,.05,.10):
  k=math.ceil(n*fraction)
  chosen=selected(pred,k)
  truth=selected(targets,k)
  ref=selected(predictions[primary_reference],k)
  base=selected(predictions[anchor],k)
  np.savez_compressed(out/f'{name}-top{k}.npz',indices=chosen,
                      predictions=pred[chosen],targets=targets[chosen])
  rows.append({'setting':name,'fraction':fraction,'k':k,
   'overlap_with_gpu_fp32':float(np.intersect1d(chosen,base).size/k),
   'overlap_with_gpu_fp16':float(np.intersect1d(chosen,ref).size/k),
   'selected_true_log_fluorescence_mean':float(targets[chosen].mean()),
   'selected_true_log_fluorescence_median':float(np.median(targets[chosen])),
   'true_topk_recall':float(np.intersect1d(chosen,truth).size/k)})
print('=== 전체 품질 ===',flush=True)
for name,row in quality.items():print(name,json.dumps(row),flush=True)
print('=== top-k 후보 선정 ===',flush=True)
for row in rows:print(json.dumps(row),flush=True)
(out/'point-results.json').write_text(json.dumps({'quality':quality,'topk':rows},indent=2))

# 이번 사후 분석은 탐색적입니다. 같은 재표본을 두 설정에 적용합니다.
# 주 비교: NPU B8 - GPU FP16 B8. test 결과를 보고 허용차를 정하지 않습니다.
a=predictions['npu_b8'];b=predictions['gpu_fp16_b8']
rng=np.random.default_rng(20261116)
repeats=2000
spearman_delta=np.empty(repeats);mae_delta=np.empty(repeats)
for r in range(repeats):
 sample=rng.integers(0,n,size=n)
 y=targets[sample]
 spearman_delta[r]=spearmanr(y,a[sample]).statistic-spearmanr(y,b[sample]).statistic
 mae_delta[r]=np.mean(np.abs(a[sample]-y))-np.mean(np.abs(b[sample]-y))
 if (r+1)%200==0:print(f'paired bootstrap {r+1}/{repeats}',flush=True)
if not np.isfinite(spearman_delta).all():raise RuntimeError('bootstrap 상관계수 확인 필요')
def ci(values,estimate):
 return {'estimate':float(estimate),'percentile_95_ci':np.quantile(values,[.025,.975]).tolist()}
bootstrap={
 'comparison':'npu_b8 minus gpu_fp16_b8','seed':20261116,'resamples':repeats,
 'method':'paired row bootstrap, percentile 95% CI',
 'spearman_delta':ci(spearman_delta,quality['npu_b8']['spearman']-quality['gpu_fp16_b8']['spearman']),
 'mae_delta':ci(mae_delta,quality['npu_b8']['mae']-quality['gpu_fp16_b8']['mae']),
 'limitations':['exploratory analysis after observing test results',
 'GFP variants may be dependent; row bootstrap assumes independent observations',
 'CI including zero is not evidence of equivalence',
 'top-k metrics here are point estimates; no top-k bootstrap interval'],
}
np.savez_compressed(out/'bootstrap-samples.npz',spearman_delta=spearman_delta,mae_delta=mae_delta)
(out/'bootstrap.json').write_text(json.dumps(bootstrap,indent=2))
manifest={'model':model,'samples':n,'settings':metadata,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'tie_break':'index ascending','k_rule':'ceil(fraction * n)',
 'missing_indices_note':'Matching targets alone cannot prove sample identity when targets repeat. Positional files rely on prior sequential extraction code.',
 'quality':quality,'topk':rows,'bootstrap':bootstrap}
(out/'summary.json').write_text(json.dumps(manifest,indent=2))
print('=== 주 비교 신뢰구간 ===',flush=True)
print(json.dumps(bootstrap,indent=2),flush=True)
print('결과 폴더:',out,flush=True)
