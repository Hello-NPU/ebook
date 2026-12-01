"""8M NPU 장치 내 풀링: 별도 artifact 컴파일 및 32개 출력 검증."""
import hashlib
import json
import pickle
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import rebel
import torch
from transformers import EsmModel

root=Path(__file__).resolve().parent.parent
out=root/'results/v1'/('esm2-8m-device-pool-check-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
artifact=root/'compiled/esm2-8m-b8-l256-device-pool-v1.rbln'
if artifact.exists():raise SystemExit('풀링 artifact가 이미 있습니다. 덮어쓰지 않습니다.')
state=json.loads(__import__('subprocess').check_output(['rbln-stat','-j'],text=True))
if state.get('contexts'):raise SystemExit('다른 NPU 작업 여부를 먼저 확인하세요.')
out.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(4)
common=root/'results/v1/numerics-32'
with np.load(common/'common-inputs.npz',allow_pickle=False) as d:
 ids=torch.from_numpy(d['input_ids'].copy())
 attention=torch.from_numpy(d['attention_mask'].copy())
 mask=torch.from_numpy(d['residue_mask'].astype(np.float32))
with np.load(common/'npu-b8.npz',allow_pickle=False) as d:
 old_embeddings=d['embeddings'].copy()
with (root/'results/esm2-8m-ridge.pkl').open('rb') as f:predictor=pickle.load(f)

class PooledEncoder(torch.nn.Module):
 def __init__(self,model):
  super().__init__();self.model=model
 def forward(self,input_ids,attention_mask,residue_mask):
  hidden=self.model(input_ids=input_ids,attention_mask=attention_mask,return_dict=False)[0].float()
  return (hidden*residue_mask.unsqueeze(-1)).sum(dim=1)/residue_mask.sum(dim=1,keepdim=True)

model=PooledEncoder(EsmModel.from_pretrained(root/'models/esm2-8m',add_pooling_layer=False)).eval()
with torch.inference_mode():
 cpu=torch.cat([model(ids[i:i+8],attention[i:i+8],mask[i:i+8]) for i in range(0,32,8)]).numpy()
# 비교 방법을 먼저 저장하며 결과에 맞춰 허용차를 정하지 않습니다.
(out/'plan.json').write_text(json.dumps({
 'scope':'compile and exploratory numerical validation; no speed claim',
 'batch':8,'length':256,'samples':32,'output_dtype':'float32',
 'pooling':'residue mean; mask excludes padding and special tokens',
 'comparators':['CPU FP32 device-pool wrapper','previous NPU hidden plus host pooling'],
 'acceptance':'compile, shape and finite only; full-test quality required before replacing baseline',
},indent=2))
start=time.perf_counter()
compiled=rebel.compile_from_torch(model,[
 ('input_ids',[8,256],torch.int64),('attention_mask',[8,256],torch.int64),
 ('residue_mask',[8,256],torch.float32)])
compiled.save(str(artifact));elapsed=time.perf_counter()-start
del compiled
runtime=rebel.Runtime(str(artifact),tensor_type='pt')
def execute():
 chunks=[]
 for i in range(0,32,8):
  x=runtime(ids[i:i+8],attention[i:i+8],mask[i:i+8])
  if isinstance(x,(tuple,list)):x=x[0]
  chunks.append(torch.as_tensor(x).detach().cpu().float().clone())
 return torch.cat(chunks).numpy()
with torch.inference_mode():first=execute();second=execute()
if first.shape!=(32,320) or not np.isfinite(first).all() or not np.isfinite(second).all():
 raise RuntimeError('출력 크기 또는 유한값 확인 필요')
def comparison(ref):
 delta=np.abs(first.astype(np.float64)-ref.astype(np.float64))
 return {'embedding_mae':float(delta.mean()),'embedding_max_difference':float(delta.max()),
 'prediction_mae':float(np.abs(predictor.predict(first.astype(np.float64))-predictor.predict(ref.astype(np.float64))).mean())}
result={
 'model':'esm2-8m','device':'npu','batch':8,'length':256,'samples':32,
 'output_shape':list(first.shape),'all_finite':True,
 'repeat_bitwise_equal':bool(np.array_equal(first,second)),
 'repeat_max_difference':float(np.abs(first-second).max()),
 'vs_cpu_pooled':comparison(cpu),'vs_previous_npu_host_pool':comparison(old_embeddings),
 'compile_and_save_seconds':elapsed,
 'logical_output_bytes_per_call_before':8*256*320*4,
 'logical_output_bytes_per_call_after':8*320*4,
 'added_input':'residue mask float32 [8,256]',
 'internal_compute_precision':'unverified',
 'artifact_sha256':hashlib.sha256(artifact.read_bytes()).hexdigest(),
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
np.savez_compressed(out/'outputs.npz',cpu_embeddings=cpu,npu_embeddings=first,
                   previous_npu_host_embeddings=old_embeddings)
(out/'result.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2),flush=True)
print('결과 폴더:',out,flush=True)
