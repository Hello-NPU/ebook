"""150M CA22 B8: 독립 프로세스 한 회의 반복성 확인 및 에너지 측정."""
import argparse
import hashlib
import json
import platform
import socket
import subprocess
import threading
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import numpy as np
import torch
import rebel

p = argparse.ArgumentParser()
p.add_argument('--repeat', type=int, required=True)
p.add_argument('--seconds', type=float, default=60)
a = p.parse_args()
if a.seconds <= 0:
    raise SystemExit('측정 시간은 양수여야 합니다.')
root = Path(__file__).resolve().parent.parent
common = root/'results/v1/energy-common-256'
manifest = json.loads((common/'gpu-manifest.json').read_text())
with np.load(common/'inputs.npz', allow_pickle=False) as d:
    ids, attention = d['input_ids'].copy(), d['attention_mask'].copy()
if ids.shape != (256,256) or attention.shape != (256,256):
    raise RuntimeError('입력 크기가 다릅니다.')
h = hashlib.sha256()
for i in range(0,256,8):
    for arr in (ids, attention):
        h.update(arr[i:i+8].tobytes())
if h.hexdigest() != manifest['input_tensor_sha256']:
    raise RuntimeError('GPU 입력 해시와 일치하지 않습니다.')

def device():
    return json.loads(subprocess.check_output(['rbln-stat','-j'], text=True, timeout=10))

before_state = device()
if before_state.get('contexts'):
    raise SystemExit('NPU context가 있습니다. 다른 사용자의 작업인지 확인한 뒤 실행하세요.')
stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
out = root/'results/v1'/f'npu-energy150m-b8-r{a.repeat}-{stamp}'
out.mkdir(parents=True, exist_ok=False)
torch.set_num_threads(4)
artifact = root/'compiled/esm2-150m-b8-l256.rbln'
artifact_hash = hashlib.sha256(artifact.read_bytes()).hexdigest()
reference_dir = root/'results/v1/numerics-32'
reference_meta = json.loads((root/'results/v1/esm2-150m/npu-check.json').read_text())
if artifact_hash != reference_meta['artifact_sha256']:
    raise RuntimeError('150M 검증 artifact 해시 불일치')
if hashlib.sha256((root/'models/esm2-150m/model.safetensors').read_bytes()).hexdigest() != reference_meta['model_sha256']:
    raise RuntimeError('150M 모델 해시 불일치')
runtime = rebel.Runtime(str(artifact), tensor_type='pt')

def execute(x, mask):
    result = runtime(x, mask)
    if isinstance(result,(list,tuple)):
        result = result[0]
    return torch.as_tensor(result).float().cpu()

# 이전 실행과 같은 test32개로 프로세스 재시작 후 출력 차이를 기록합니다.
with np.load(reference_dir/'common-inputs.npz',allow_pickle=False) as d:
    test_ids = d['input_ids'].copy()
    test_mask = d['attention_mask'].copy()
with np.load(root/'results/v1/esm2-150m/cpu-npu-common32.npz',allow_pickle=False) as d:
    reference = d['npu_hidden'].copy()
with torch.inference_mode():
    current = torch.cat([execute(torch.from_numpy(test_ids[i:i+8].copy()),
                       torch.from_numpy(test_mask[i:i+8].copy()))
                       for i in range(0,32,8)]).numpy()
if not np.isfinite(current).all():
    raise RuntimeError('재로드 출력에 비정상 값이 있습니다.')
repeat_check = {
    'artifact_sha256': artifact_hash,
    'bitwise_equal_to_previous_process': bool(np.array_equal(current,reference)),
    'max_absolute_difference': float(np.max(np.abs(current-reference))),
    'samples':32,
}
(out/'reload-check.json').write_text(json.dumps(repeat_check,indent=2))
print('독립 프로세스 재로드 비교:',json.dumps(repeat_check),flush=True)

batches = [(torch.from_numpy(ids[i:i+8].copy()),
            torch.from_numpy(attention[i:i+8].copy())) for i in range(0,256,8)]
samples, errors = [], []
stop = threading.Event()
def monitor():
    while not stop.is_set():
        left = time.perf_counter()
        try:
            data = device()
            right = time.perf_counter()
            card = next(x for x in data['devices'] if x['npu']==0)
            value = card['card_power']
            if not value.endswith('uW'):
                raise RuntimeError(f'예상과 다른 전력 단위: {value}')
            samples.append({'time':(left+right)/2, 'query_seconds':right-left,
                            'watts':float(value[:-2])/1e6, 'device_state':data})
        except Exception as exc:
            errors.append(str(exc))
        stop.wait(1)

with torch.inference_mode():
    index = 0
    warm = time.perf_counter()
    while time.perf_counter()-warm < 5:
        output = execute(*batches[index%len(batches)])
        index += 1
    if output.shape != (8,256,640) or not torch.isfinite(output).all():
        raise RuntimeError('준비 실행 출력을 확인하세요.')
    thread = threading.Thread(target=monitor)
    thread.start()
    calls = 0
    start = time.perf_counter()
    try:
        while time.perf_counter()-start < a.seconds:
            output = execute(*batches[index%len(batches)])
            index += 1
            calls += 1
        end = time.perf_counter()
    finally:
        stop.set()
        thread.join()
valid = [s for s in samples if start <= s['time'] <= end]
(out/'trace.json').write_text(json.dumps({'start':start,'end':end,'samples':samples,'errors':errors},indent=2))
if errors or len(valid)<10:
    raise RuntimeError(f'전력 기록 확인 필요: 샘플{len(valid)}, 오류{errors}')
elapsed = end-start
watts = float(np.mean([s['watts'] for s in valid]))
row = {
    'model':'esm2-150m', 'model_sha256':reference_meta['model_sha256'],
    'device':'npu', 'precision':'internal unverified', 'batch_size':8,
    'repeat':a.repeat, 'run_id':out.name, 'elapsed_seconds':elapsed,
    'processed_sequences':calls*8, 'sequences_per_second':calls*8/elapsed,
    'mean_card_power_w':watts, 'estimated_j_per_sequence':watts*elapsed/(calls*8),
    'power_samples':len(valid),
    'power_sample_interval_mean_seconds':float(np.mean(np.diff([s['time'] for s in valid]))),
    'last_output_all_finite':bool(torch.isfinite(output).all().item()),
    'input_tensor_sha256':h.hexdigest(), 'artifact_sha256':artifact_hash,
    'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'host':socket.gethostname(),'python':platform.python_version(),
    'versions':{k:version(k) for k in ['torch','rebel-compiler','numpy']},
    'before_state':before_state,'after_state':device(),
    'energy_method':'arithmetic mean sampled card power times elapsed',
    'idle_power_subtracted':False,'host_energy_included':False,
    'scope':'host input + model + full hidden FP32 host output; no pooling or Ridge',
    'finished_utc':datetime.now(timezone.utc).isoformat(),
}
(out/'result.json').write_text(json.dumps(row,indent=2))
print(json.dumps({k:v for k,v in row.items() if k not in ['before_state','after_state']},indent=2),flush=True)
print('결과 폴더:',out,flush=True)
