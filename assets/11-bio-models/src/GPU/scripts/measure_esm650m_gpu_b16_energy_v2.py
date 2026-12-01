"""ESM-2 650M B16 GPU 정밀도별 연속 부하 카드 에너지 비교."""
import argparse
import hashlib
import json
import os
import pickle
import random
import socket
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('--gpu-id', default='1')
parser.add_argument('--seconds', type=float, default=60)
parser.add_argument('--repeats', type=int, default=3)
args = parser.parse_args()

def smi(query):
    return subprocess.check_output(['nvidia-smi', '-i', args.gpu_id, '--query-gpu=' + query, '--format=csv,noheader,nounits'], text=True, timeout=10).strip()
uuid = smi('uuid')
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = uuid
import lmdb
import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel
root = Path(__file__).resolve().parent.parent
stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
out = root / 'results/v2' / ('gpu-energy650m-b16-r' + os.environ.get('ENERGY_REPEAT', 'NA') + '-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
out.mkdir(parents=True, exist_ok=False)
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
if args.seconds <= 0 or args.repeats < 1:
    raise SystemExit('측정 시간·반복 횟수를 확인하세요.')
if not torch.cuda.is_available():
    raise SystemExit('GPU를 사용할 수 없습니다.')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def state():
    result = {}
    for key, command in {'device': ['nvidia-smi', '-i', uuid, '--query-gpu=uuid,pci.bus_id,name,power.draw,temperature.gpu,clocks.current.sm,clocks.current.memory,utilization.gpu,memory.used', '--format=csv,noheader'], 'compute_processes': ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_memory', '--format=csv,noheader']}.items():
        try:
            result[key] = subprocess.check_output(command, text=True, timeout=10)
        except Exception as exc:
            result[key] = str(exc)
    return result
env = lmdb.open(str(root / 'datasets/fluorescence/fluorescence_train.lmdb'), readonly=True, lock=False, readahead=False)
with env.begin() as txn:
    sequences = [pickle.loads(txn.get(str(i).encode()))['primary'] for i in range(256)]
env.close()
tokenizer = AutoTokenizer.from_pretrained(root / 'models/esm2-650m')
batches = [tokenizer(sequences[i:i + 8], padding='max_length', max_length=256, truncation=False, return_tensors='pt') for i in range(0, 256, 8)]
input_hash = hashlib.sha256()
for batch in batches:
    for key in ('input_ids', 'attention_mask'):
        input_hash.update(batch[key].numpy().tobytes())
expected = json.loads((root / 'results/v1/energy-common-256/input-check.json').read_text())
if input_hash.hexdigest() != expected['input_tensor_sha256']:
    raise RuntimeError('기존 공통256개 입력 해시와 다릅니다.')
if sha(root / 'models/esm2-650m/model.safetensors') != 'a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0':
    raise RuntimeError('650M 모델 해시 불일치')
reference_path = root / 'results/v2/esm2-650m/gpu-check-20261117-052125-067700/common-train-256.npz'
with np.load(reference_path, allow_pickle=False) as reference:
    actual_ids = np.concatenate([batch['input_ids'].cpu().numpy() for batch in batches])
    actual_mask = np.concatenate([batch['attention_mask'].cpu().numpy() for batch in batches])
    if not np.array_equal(actual_ids, reference['input_ids']):
        raise RuntimeError('공통 입력 input_ids 불일치')
    if not np.array_equal(actual_mask, reference['attention_mask']):
        raise RuntimeError('공통 입력 attention_mask 불일치')
actual_uuid = str(torch.cuda.get_device_properties(0).uuid)
if actual_uuid.removeprefix('GPU-') != str(uuid).removeprefix('GPU-'):
    raise RuntimeError('연산 GPU와 전력 조회 GPU가 다릅니다.')
print('650M 공통 입력·GPU UUID 검증 완료', flush=True)
manifest = {'protocol_version': 'v2-energy-full-hidden-fp32-host', 'independent_repeat': os.environ.get('ENERGY_REPEAT'), 'model_revision': '08e4846e537177426273712802403f7ba8261b6c', 'common_input_file_sha256': sha(reference_path), 'model': 'esm2-650m', 'host': socket.gethostname(), 'gpu_uuid': uuid, 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0), 'script_sha256': sha(Path(__file__)), 'model_sha256': sha(root / 'models/esm2-650m/model.safetensors'), 'input_tensor_sha256': input_hash.hexdigest(), 'dataset': 'fluorescence train indices 0..255', 'batch': 16, 'length': 256, 'warmup_seconds': 5, 'measurement_seconds': args.seconds, 'repeats': args.repeats, 'output_transfer_dtype': 'float32', 'autocast': False, 'scope': 'host input transfer + model + cast output to FP32 + full hidden CPU copy', 'excluded': ['tokenization', 'pooling', 'Ridge', 'model loading', 'host energy'], 'energy_method': 'arithmetic mean sampled card power times elapsed', 'idle_power_subtracted': False, 'note': '저정밀 GPU 출력도 전송 전에 FP32로 변환한다.'}
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2))

# 앞에서 검증한 동일 입력을 B16으로 재구성합니다.
batches = [
    {
        'input_ids': torch.from_numpy(actual_ids[i:i + 16].copy()),
        'attention_mask': torch.from_numpy(actual_mask[i:i + 16].copy()),
    }
    for i in range(0, 256, 16)
]
if len(batches) != 16:
    raise RuntimeError('B16 입력 배치 개수 불일치')
for batch in batches:
    if tuple(batch['input_ids'].shape) != (16, 256):
        raise RuntimeError('B16 입력 크기 불일치')

manifest['input_hash_layout'] = (
    'canonical B8 input layout; verified before regrouping to B16'
)
manifest['source_script_sha256'] = sha(
    root / 'scripts/measure_esm650m_gpu_energy_v2.py'
)
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
print('동일 공통 입력을 B16으로 재구성 완료', flush=True)

results = []
dtypes = {'fp16': torch.float16}
rng = random.Random(20261116)
for repeat in range(1, args.repeats + 1):
    order = list(dtypes)
    rng.shuffle(order)
    for precision in order:
        if precision == 'bf16' and (not torch.cuda.is_bf16_supported()):
            raise RuntimeError('BF16 지원을 확인할 수 없습니다.')
        print(f'반복 {repeat}/{args.repeats}, {precision}, B16', flush=True)
        before_state = state()
        model = EsmModel.from_pretrained(root / 'models/esm2-650m', add_pooling_layer=False).eval().to('cuda', dtype=dtypes[precision])

        def run(batch):
            inputs = {k: v.to('cuda') for k, v in batch.items()}
            return model(**inputs).last_hidden_state.float().cpu()
        with torch.inference_mode():
            index = 0
            warm = time.perf_counter()
            while time.perf_counter() - warm < 5:
                output = run(batches[index % len(batches)])
                index += 1
            if not torch.isfinite(output).all().item():
                raise RuntimeError('준비 실행 출력에 비정상 값이 있습니다.')
            torch.cuda.synchronize()
            samples, errors = ([], [])
            stop = threading.Event()

            def monitor():
                while not stop.is_set():
                    a = time.perf_counter()
                    try:
                        text = subprocess.check_output(['nvidia-smi', '-i', uuid, '--query-gpu=power.draw,temperature.gpu,clocks.current.sm,utilization.gpu', '--format=csv,noheader,nounits'], text=True, timeout=10)
                        b = time.perf_counter()
                        values = text.strip().split(',')
                        samples.append({'time': (a + b) / 2, 'query_seconds': b - a, 'watts': float(values[0]), 'raw': text.strip()})
                    except Exception as exc:
                        errors.append(str(exc))
                    stop.wait(1)
            thread = threading.Thread(target=monitor)
            thread.start()
            calls = 0
            start = time.perf_counter()
            try:
                while time.perf_counter() - start < args.seconds:
                    output = run(batches[index % len(batches)])
                    calls += 1
                    index += 1
                torch.cuda.synchronize()
                end = time.perf_counter()
            finally:
                stop.set()
                thread.join()
        valid = [s for s in samples if start <= s['time'] <= end]
        trace = {'start': start, 'end': end, 'samples': samples, 'errors': errors}
        tag = f'{precision}-r{repeat}'
        (out / (tag + '-trace.json')).write_text(json.dumps(trace, indent=2))
        if errors or len(valid) < 10:
            raise RuntimeError(f'전력 기록 확인 필요: {len(valid)}개, 오류 {errors}')
        elapsed = end - start
        processed = calls * 16
        mean_w = float(np.mean([s['watts'] for s in valid]))
        row = {'device': 'gpu', 'precision': precision, 'batch_size': 16, 'repeat': repeat, 'gpu_uuid': uuid, 'elapsed_seconds': elapsed, 'processed_sequences': processed, 'sequences_per_second': processed / elapsed, 'mean_card_power_w': mean_w, 'estimated_j_per_sequence': mean_w * elapsed / processed, 'power_samples': len(valid), 'power_sample_interval_mean_seconds': float(np.mean(np.diff([s['time'] for s in valid]))), 'power_sample_span_seconds': valid[-1]['time'] - valid[0]['time'], 'last_output_all_finite': bool(torch.isfinite(output).all().item()), 'before_state': before_state, 'after_state': state(), 'finished_utc': datetime.now(timezone.utc).isoformat()}
        results.append(row)
        (out / (tag + '-result.json')).write_text(json.dumps(row, indent=2))
        (out / 'results.json').write_text(json.dumps(results, indent=2))
        print(json.dumps({k: v for k, v in row.items() if k not in ('before_state', 'after_state')}, indent=2), flush=True)
        del model, output
        torch.cuda.empty_cache()
summary = []
for precision in dtypes:
    rows = [r for r in results if r['precision'] == precision]
    item = {'precision': precision, 'batch': 16, 'n_runs': len(rows)}
    for key in ('sequences_per_second', 'mean_card_power_w', 'estimated_j_per_sequence'):
        vals = [r[key] for r in rows]
        item[key] = {'individual': vals, 'mean': float(np.mean(vals)), 'sample_std': float(np.std(vals, ddof=1)) if len(vals) > 1 else None}
    summary.append(item)
(out / 'summary.json').write_text(json.dumps(summary, indent=2))
print('=== 완료 ===', flush=True)
for row in summary:
    print(f'{row['precision']}: {row['sequences_per_second']['mean']:.2f} 서열/s, {row['mean_card_power_w']['mean']:.2f} W, {row['estimated_j_per_sequence']['mean'] * 1000:.2f} mJ/서열', flush=True)
print('결과 폴더:', out, flush=True)
