"""NPU의 두 풀링 방식: 호스트에 서열 벡터가 준비될 때까지 비교."""
import hashlib
import json
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import rebel
from transformers import AutoTokenizer

root=Path(__file__).resolve().parent.parent
out=root/'results/v1'/('esm2-8m-pooling-energy-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
out.mkdir(parents=True,exist_ok=False)
def state():return json.loads(subprocess.check_output(['rbln-stat','-j'],text=True,timeout=10))
if state().get('contexts'):raise SystemExit('다른 NPU 작업 여부를 확인하세요.')
common=root/'results/v1/energy-common-256'
with np.load(common/'inputs.npz',allow_pickle=False) as d:
 ids=d['input_ids'].copy();attention=d['attention_mask'].copy()
expected=json.loads((common/'gpu-manifest.json').read_text())['input_tensor_sha256']
h=hashlib.sha256()
for i in range(0,256,8):
 for x in [ids,attention]:h.update(x[i:i+8].tobytes())
if h.hexdigest()!=expected:raise RuntimeError('공통 입력 해시 불일치')
tok=AutoTokenizer.from_pretrained(root/'models/esm2-8m')
special=np.isin(ids,np.asarray(tok.all_special_ids))
mask=(attention.astype(bool)&~special)
batches=[(torch.from_numpy(ids[i:i+8].copy()),torch.from_numpy(attention[i:i+8].copy()),
          mask[i:i+8].copy(),torch.from_numpy(mask[i:i+8].astype(np.float32))) for i in range(0,256,8)]
artifacts={
 'host_pool':root/'compiled/esm2-8m-b8-l256.rbln',
 'device_pool':root/'compiled/esm2-8m-b8-l256-device-pool-v1.rbln',
}
expected_artifacts={'host_pool':'d7412df7cc63207a9ddaf71bf1575b7d329a5f3ba0fad0c6ded946ef2c9a8b56',
 'device_pool':'4839f381d39bab607ed383b264a92412a29a9e41b81c78bc98a3e168cfc0bc4c'}
for mode,p in artifacts.items():
 if hashlib.sha256(p.read_bytes()).hexdigest()!=expected_artifacts[mode]:raise RuntimeError('artifact 해시 불일치')
plan={'scope':'input transfer + model + pooling + host sequence embeddings float64; excludes Ridge and tokenization',
 'batch':8,'length':256,'seconds':60,'warmup_seconds':5,'repeats':3,
 'order':[['host_pool','device_pool'],['device_pool','host_pool'],['host_pool','device_pool']],
 'input_tensor_sha256':h.hexdigest(),'artifact_sha256':expected_artifacts,
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'note':'scope differs from previous full-hidden inference benchmarks; use only within this comparison',
 'quality_note':'device pooling degraded full-test quality with the fixed predictor; no equivalence claim',
 'energy_method':'mean sampled card power times elapsed; no idle subtraction; no host energy'}
(out/'plan.json').write_text(json.dumps(plan,indent=2))
torch.set_num_threads(4)
results=[]
for repeat,order in enumerate(plan['order'],1):
 for mode in order:
  if state().get('contexts'):raise RuntimeError('새 실행 전 context 확인 필요')
  before=state()
  runtime=rebel.Runtime(str(artifacts[mode]),tensor_type='pt')
  def run(batch):
   x,a,m,m_device=batch
   y=runtime(x,a) if mode=='host_pool' else runtime(x,a,m_device)
   if isinstance(y,(list,tuple)):y=y[0]
   y=torch.as_tensor(y).detach().cpu().float().numpy()
   if mode=='host_pool':
    return ((y*m[...,None]).sum(axis=1)/m.sum(axis=1,keepdims=True)).astype(np.float64)
   return y.astype(np.float64)
  print(f'{mode} 반복{repeat}/3',flush=True)
  index=0
  with torch.inference_mode():
   warm=time.perf_counter()
   while time.perf_counter()-warm<5:
    output=run(batches[index%32]);index+=1
   if output.shape!=(8,320) or not np.isfinite(output).all():raise RuntimeError('출력 확인 필요')
   samples=[];errors=[];stop=threading.Event()
   def monitor():
    while not stop.is_set():
     left=time.perf_counter()
     try:
      d=state();right=time.perf_counter();card=next(v for v in d['devices'] if v['npu']==0)
      value=card['card_power']
      if not value.endswith('uW'):raise RuntimeError('전력 단위 확인 필요')
      samples.append({'time':(left+right)/2,'watts':float(value[:-2])/1e6,'state':d})
     except Exception as exc:errors.append(str(exc))
     stop.wait(1)
   thread=threading.Thread(target=monitor);thread.start()
   calls=0;start=time.perf_counter()
   try:
    while time.perf_counter()-start<60:
     output=run(batches[index%32]);index+=1;calls+=1
    end=time.perf_counter()
   finally:
    stop.set();thread.join()
  tag=f'{mode}-r{repeat}'
  (out/(tag+'-trace.json')).write_text(json.dumps({'start':start,'end':end,'samples':samples,'errors':errors},indent=2))
  valid=[s for s in samples if start<=s['time']<=end]
  if errors or len(valid)<10:raise RuntimeError('전력 기록 확인 필요')
  elapsed=end-start;watts=float(np.mean([s['watts'] for s in valid]))
  row={'mode':mode,'repeat':repeat,'elapsed_seconds':elapsed,'processed_sequences':calls*8,
   'sequences_per_second':calls*8/elapsed,'mean_card_power_w':watts,
   'estimated_j_per_sequence':watts*elapsed/(calls*8),'power_samples':len(valid),
   'last_output_all_finite':bool(np.isfinite(output).all()),'before_state':before,'after_state':state()}
  results.append(row)
  (out/'results.json').write_text(json.dumps(results,indent=2))
  print(json.dumps({k:v for k,v in row.items() if not k.endswith('_state')},indent=2),flush=True)
  del runtime
summary=[]
for mode in artifacts:
 rows=[r for r in results if r['mode']==mode]
 item={'mode':mode,'n_runs':len(rows)}
 for key in ['sequences_per_second','mean_card_power_w','estimated_j_per_sequence']:
  values=[r[key] for r in rows]
  item[key]={'mean':float(np.mean(values)),'sample_std':float(np.std(values,ddof=1)),'individual':values}
 summary.append(item)
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print('=== 풀링 비교 완료 ===',flush=True)
print(json.dumps(summary,indent=2),flush=True)
print('결과 폴더:',out,flush=True)
