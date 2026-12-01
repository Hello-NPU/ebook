import argparse
import fcntl
import hashlib
import json
import os
import re
import socket
import subprocess
import threading
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import rebel
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--repeat", type=int, required=True)
parser.add_argument("--seconds", type=float, default=60)
args = parser.parse_args()
if args.repeat < 1 or args.seconds <= 0:
    raise SystemExit("반복 번호 또는 측정 시간을 확인하세요.")

ROOT = Path("/home/<user>/npu-data/bio-model")
BASE = ROOT / "results/v2/esm2-3b"
CHECK = BASE / "npu-b8-check-20261117-103430-650983"
GPU_CHECK = (
    ROOT / "results/v2/esm2-650m" / "incoming-gpu-20261117-052125/unpacked"
    / "results/v2/esm2-650m/gpu-check-20261117-052125-067700"
)
INPUT = GPU_CHECK / "common-train-256.npz"

lock = (BASE / ".npu-energy.lock").open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("3B NPU 에너지 측정이 이미 실행 중입니다.")

def state():
    return json.loads(subprocess.check_output(
        ["rbln-stat", "-j"], text=True, timeout=15
    ))

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def watts(value):
    match = re.fullmatch(
        r"\s*([0-9]+(?:\.[0-9]+)?)\s*(uW|µW|mW|W)\s*",
        str(value),
    )
    if not match:
        raise RuntimeError(f"예상과 다른 전력 단위: {value}")
    return float(match[1]) * {
        "uW": 1e-6, "µW": 1e-6, "mW": 1e-3, "W": 1.0
    }[match[2]]

if not (CHECK / "COMPLETED.json").is_file():
    raise SystemExit("3B B8 수치 검증 완료 기록이 없습니다.")

before = state()
if before.get("contexts"):
    raise SystemExit("NPU 컨텍스트가 있습니다. 다른 작업을 확인하세요.")
devices = [d for d in before["devices"] if int(d["npu"]) == 0]
if len(devices) != 1:
    raise SystemExit("NPU 0을 확인할 수 없습니다.")
device_uuid = devices[0]["uuid"]
watts(devices[0]["card_power"])

check_manifest = json.loads((CHECK / "manifest.json").read_text())
check_summary = json.loads((CHECK / "summary.json").read_text())
gpu_summary = json.loads((GPU_CHECK / "summary.json").read_text())
artifact = Path(check_manifest["artifact"])
if sha(artifact) != check_summary["artifact_sha256"]:
    raise RuntimeError("산출물 해시 불일치")
if sha(INPUT) != gpu_summary["train_input_file_sha256"]:
    raise RuntimeError("공통 입력 파일 해시 불일치")

with np.load(INPUT, allow_pickle=False) as data:
    ids = torch.from_numpy(data["input_ids"].copy())
    attention = torch.from_numpy(data["attention_mask"].copy())
if tuple(ids.shape) != (256, 256) or attention.shape != ids.shape:
    raise RuntimeError("공통 입력 크기 불일치")

# GPU B8 에너지 코드와 같은 순서로 입력 해시를 계산합니다.
digest = hashlib.sha256()
for start in range(0, 256, 8):
    for value in (ids[start:start+8], attention[start:start+8]):
        digest.update(value.numpy().tobytes())
input_hash = digest.hexdigest()
if input_hash != (
    "a89f1493f3d8cf6c168ca035e17d1eb449b301eeb82e88a706fe3e50b745c91a"
):
    raise RuntimeError("GPU 에너지 공통 입력 해시와 다릅니다.")

torch.set_num_threads(4)
stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
out = BASE / f"npu-energy-b8-r{args.repeat}-{stamp}"
out.mkdir(exist_ok=False)

def save(name, value):
    (out / name).write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

save("manifest.json", {
    "model": "esm2-3b",
    "revision": check_manifest["revision"],
    "host": socket.gethostname(),
    "pid": os.getpid(),
    "independent_repeat": args.repeat,
    "npu_uuid": device_uuid,
    "batch": 8,
    "length": 256,
    "input_tensor_sha256": input_hash,
    "input_file_sha256": sha(INPUT),
    "artifact_sha256": check_summary["artifact_sha256"],
    "weight_files": check_manifest["weight_files"],
    "script_sha256": sha(Path(__file__)),
    "torch": torch.__version__,
    "rebel_compiler": version("rebel-compiler"),
    "warmup_seconds": 5,
    "measurement_seconds": args.seconds,
    "scope": "host input + model + FP32 full hidden host copy",
    "excluded": ["tokenization", "pooling", "Ridge",
                 "model loading", "host energy"],
    "energy_method": "arithmetic mean sampled card power times elapsed",
    "idle_power_subtracted": False,
    "internal_compute_precision": "unverified",
    "before_device_state": before,
})

if state().get("contexts"):
    raise RuntimeError("다른 NPU 컨텍스트가 생겨 중단합니다.")
runtime = rebel.Runtime(str(artifact), tensor_type="pt")

def run(index):
    start = (index % 32) * 8
    value = runtime(ids[start:start+8], attention[start:start+8])
    if isinstance(value, (tuple, list)):
        value = value[0]
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    return value.detach().cpu().float()

print("결과 폴더:", out, flush=True)
print("공통 입력 해시:", input_hash, flush=True)
print("준비 실행 5초", flush=True)
index = 0
with torch.inference_mode():
    warm_start = time.perf_counter()
    while time.perf_counter() - warm_start < 5:
        output = run(index)
        index += 1
if tuple(output.shape) != (8, 256, 2560):
    raise RuntimeError("출력 크기 불일치")
if not torch.isfinite(output).all().item():
    raise RuntimeError("준비 출력에 NaN/Inf가 있습니다.")

samples, errors = [], []
stop = threading.Event()

def monitor():
    while not stop.is_set():
        a = time.perf_counter()
        try:
            current = state()
            b = time.perf_counter()
            device = next(
                d for d in current["devices"]
                if d["uuid"] == device_uuid
            )
            samples.append({
                "time": (a+b)/2,
                "query_seconds": b-a,
                "watts": watts(device["card_power"]),
                "raw": current,
            })
        except Exception as exc:
            errors.append(str(exc))
        stop.wait(1)

thread = threading.Thread(target=monitor)
print(f"추론·전력 측정 {args.seconds}초", flush=True)
thread.start()
calls = 0
start_time = time.perf_counter()
try:
    with torch.inference_mode():
        while time.perf_counter() - start_time < args.seconds:
            output = run(index)
            index += 1
            calls += 1
    end_time = time.perf_counter()
finally:
    stop.set()
    thread.join()

save("power-trace.json", {
    "start": start_time, "end": end_time,
    "samples": samples, "errors": errors,
})
valid = [
    s for s in samples
    if start_time <= s["time"] <= end_time
]
if errors or len(valid) < 10:
    raise RuntimeError(f"전력 샘플 확인 필요: {len(valid)}개, {errors}")
if not torch.isfinite(output).all().item():
    raise RuntimeError("마지막 출력에 NaN/Inf가 있습니다.")

elapsed = end_time - start_time
processed = calls * 8
mean_w = float(np.mean([s["watts"] for s in valid]))
row = {
    "device": "npu",
    "model": "esm2-3b",
    "batch_size": 8,
    "independent_repeat": args.repeat,
    "elapsed_seconds": elapsed,
    "processed_sequences": processed,
    "sequences_per_second": processed / elapsed,
    "mean_card_power_w": mean_w,
    "estimated_j_per_sequence": mean_w * elapsed / processed,
    "power_samples": len(valid),
    "power_sample_interval_mean_seconds": float(
        np.mean(np.diff([s["time"] for s in valid]))
    ),
    "power_sample_span_seconds": valid[-1]["time"]-valid[0]["time"],
    "last_output_all_finite": True,
    "after_device_state": state(),
}
save("results.json", [row])
save("COMPLETED.json", {
    "completed": True,
    "finished_utc": datetime.now(timezone.utc).isoformat(),
})
print(json.dumps(
    {k: v for k, v in row.items() if k != "after_device_state"},
    indent=2,
), flush=True)
print("측정 완료:", out, flush=True)
