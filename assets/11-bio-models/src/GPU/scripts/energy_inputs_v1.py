"""GPU 서버에서 기존 에너지 측정의 공통 입력을 내보냅니다."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import lmdb
import numpy as np
from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument('--gpu-run', required=True)
a = p.parse_args()
root = Path(__file__).resolve().parent.parent
run = Path(a.gpu_run)
manifest = json.loads((run / 'manifest.json').read_text())
out = root / 'results/v1/energy-common-256'
out.mkdir(parents=True, exist_ok=True)
if (out / 'inputs.npz').exists():
    raise SystemExit('기존 입력 파일이 있습니다. 덮어쓰지 않습니다.')
env = lmdb.open(str(root/'datasets/fluorescence/fluorescence_train.lmdb'),
                readonly=True, lock=False, readahead=False)
with env.begin() as txn:
    sequences = [pickle.loads(txn.get(str(i).encode()))['primary'] for i in range(256)]
env.close()
tok = AutoTokenizer.from_pretrained(root/'models/esm2-8m')
x = tok(sequences, padding='max_length', max_length=256,
        truncation=False, return_tensors='np')
ids = x['input_ids'].astype(np.int64)
attention = x['attention_mask'].astype(np.int64)
h = hashlib.sha256()
for i in range(0,256,8):
    for arr in (ids, attention):
        h.update(arr[i:i+8].tobytes())
actual = h.hexdigest()
if actual != manifest['input_tensor_sha256']:
    raise RuntimeError('기존 GPU 실행과 입력 해시가 다릅니다.')
np.savez_compressed(out/'inputs.npz', input_ids=ids, attention_mask=attention)
(out/'gpu-manifest.json').write_text(json.dumps(manifest, indent=2))
(out/'input-check.json').write_text(json.dumps({
    'input_tensor_sha256': actual, 'matches_gpu_run': True,
    'gpu_run': str(run), 'input_npz_sha256': hashlib.sha256((out/'inputs.npz').read_bytes()).hexdigest()
}, indent=2))
print('GPU 실행 입력 해시 일치:', actual)
print('저장:', out)
