import fcntl
import hashlib
import json
import os
import pickle
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from transformers import EsmModel

ROOT = Path("/home/<user>/gpu-data/bio-model")
BASE = ROOT / "results/v2/esm2-650m"
REFERENCE = BASE / "gpu-check-20261117-052125-067700"
QUALITY = BASE / "gpu-full-20261117-054130-817835"
MODEL = ROOT / "models/esm2-650m"
UUID = "GPU-a5c04cd3-82f8-6f08-8237-6ca59159191f"

lock = (BASE / ".gpu-batch-pilot.lock").open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("배치 탐색이 이미 실행 중입니다.")

# 동일 카드의 다른 계산 프로세스가 있으면 시작하지 않습니다.
processes = subprocess.check_output(
    [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid",
        "--format=csv,noheader,nounits",
    ],
    text=True,
)
for line in processes.splitlines():
    fields = [x.strip() for x in line.split(",")]
    if len(fields) == 2 and fields[0] == UUID:
        if int(fields[1]) != os.getpid():
            raise SystemExit(
                f"GPU에 다른 계산 프로세스가 있습니다: PID {fields[1]}"
            )

if not torch.cuda.is_available():
    raise SystemExit("GPU 사용 불가")

actual_uuid = str(torch.cuda.get_device_properties(0).uuid)
if actual_uuid.removeprefix("GPU-") != UUID.removeprefix("GPU-"):
    raise SystemExit("예상과 다른 GPU가 선택됐습니다.")

torch.set_num_threads(4)
torch.manual_seed(20261117)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
out = BASE / f"gpu-batch-pilot-{stamp}"
out.mkdir(exist_ok=False)

def save(name, value):
    (out / name).write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

input_path = REFERENCE / "common-train-256.npz"
expected = json.loads((REFERENCE / "summary.json").read_text())

if sha(input_path) != expected["train_input_file_sha256"]:
    raise RuntimeError("공통 입력 파일 해시 불일치")
if sha(MODEL / "model.safetensors") != expected["model_sha256"]:
    raise RuntimeError("모델 해시 불일치")
if not (QUALITY / "COMPLETED.json").is_file():
    raise RuntimeError("기존 품질 평가 완료 기록이 없습니다.")

with np.load(input_path, allow_pickle=False) as data:
    ids = torch.from_numpy(data["input_ids"].copy())
    attention = torch.from_numpy(data["attention_mask"].copy())
    mask = data["residue_mask"].astype(bool)

if tuple(ids.shape) != (256, 256):
    raise RuntimeError(f"예상과 다른 입력 크기: {ids.shape}")

with (QUALITY / "ridge.pkl").open("rb") as f:
    predictor = pickle.load(f)

save("manifest.json", {
    "model": "esm2-650m",
    "precision": "fp16",
    "gpu_uuid": actual_uuid,
    "model_sha256": expected["model_sha256"],
    "input_file_sha256": sha(input_path),
    "script_sha256": sha(Path(__file__)),
    "predictor_sha256": sha(QUALITY / "ridge.pkl"),
    "data": "fluorescence train indices 0..255",
    "length": 256,
    "warmup_calls": 10,
    "pilot_seconds": 10,
    "n_runs_per_batch": 1,
    "scope": "host input + model + FP32 full hidden host copy",
    "energy_measured": False,
    "note": "예비 측정이며 최종 반복 성능 통계가 아님",
})

print("실행 폴더:", out, flush=True)
print("650M FP16 모델 로드", flush=True)

model = EsmModel.from_pretrained(
    MODEL, local_files_only=True, add_pooling_layer=False
).eval().to(device="cuda", dtype=torch.float16)

@torch.inference_mode()
def run(start, batch):
    return model(
        input_ids=ids[start:start+batch].to("cuda"),
        attention_mask=attention[start:start+batch].to("cuda"),
    ).last_hidden_state.float().cpu()

def first32(batch):
    parts = []
    for start in range(0, 32, batch):
        hidden = run(start, batch).numpy()
        residue_mask = mask[start:start+batch]
        embedding = (
            (hidden * residue_mask[..., None]).sum(axis=1)
            / residue_mask.sum(axis=1, keepdims=True)
        ).astype(np.float64)
        parts.append(embedding)

    result = np.concatenate(parts)
    if not np.isfinite(result).all():
        raise RuntimeError("비정상 임베딩")
    return result

print("B8 기준: train 첫 32개 특징 계산", flush=True)
reference = first32(8)
reference_predictions = predictor.predict(reference)

np.savez_compressed(
    out / "train32-b8-reference.npz",
    embeddings=reference,
    predictions=reference_predictions,
)

rows = []
candidates = [1, 4, 8, 16]

for batch in candidates:
    print(f"\nB{batch} 준비 실행 10회", flush=True)
    try:
        for i in range(10):
            output = run((i % (256 // batch)) * batch, batch)

        if not torch.isfinite(output).all().item():
            raise RuntimeError("준비 출력에 NaN/Inf가 있습니다.")

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        timings = []
        calls = 0
        print(f"B{batch} 예비 측정 10초", flush=True)
        start_time = time.perf_counter()

        while time.perf_counter() - start_time < 10:
            position = (calls % (256 // batch)) * batch
            call_start = time.perf_counter()
            output = run(position, batch)
            timings.append(time.perf_counter() - call_start)
            calls += 1

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start_time
        finite = bool(torch.isfinite(output).all().item())

        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        free_bytes, total_bytes = torch.cuda.mem_get_info()

        embedding = first32(batch)
        predictions = predictor.predict(embedding)
        if not finite or not np.isfinite(predictions).all():
            raise RuntimeError("출력 또는 예측에 NaN/Inf가 있습니다.")

        cosine = (
            (embedding * reference).sum(axis=1)
            / (
                np.linalg.norm(embedding, axis=1)
                * np.linalg.norm(reference, axis=1)
            )
        )

        row = {
            "batch": batch,
            "status": "success",
            "elapsed_seconds": elapsed,
            "calls": calls,
            "sequences_per_second": calls * batch / elapsed,
            "median_call_ms": float(np.median(timings) * 1000),
            "p95_call_ms": float(np.percentile(timings, 95) * 1000),
            "torch_peak_allocated_gib": peak_allocated / 1024**3,
            "torch_peak_reserved_gib": peak_reserved / 1024**3,
            "device_free_after_gib": free_bytes / 1024**3,
            "all_finite": finite,
            "train32_embedding_mean_cosine_vs_b8": float(cosine.mean()),
            "train32_prediction_mae_vs_b8": float(
                np.abs(predictions-reference_predictions).mean()
            ),
        }

        np.savez_compressed(
            out / f"train32-b{batch}.npz",
            embeddings=embedding,
            predictions=predictions,
        )
        rows.append(row)
        save("results.json", rows)
        print(json.dumps(row, indent=2, ensure_ascii=False), flush=True)

        if batch == 16 and free_bytes > total_bytes * 0.5:
            candidates.append(32)
            print("메모리 여유가 있어 B32도 추가합니다.", flush=True)

    except torch.OutOfMemoryError as exc:
        rows.append({
            "batch": batch,
            "status": "out_of_memory",
            "error": str(exc),
        })
        save("results.json", rows)
        print(f"B{batch}: 메모리 부족. 더 큰 배치는 생략합니다.",
              flush=True)
        break

print("\n=== 650M GPU 배치 예비 비교 완료 ===", flush=True)
for row in rows:
    if row["status"] == "success":
        print(
            f"B{row['batch']:2d} | "
            f"{row['sequences_per_second']:.2f} 서열/s | "
            f"중앙값 {row['median_call_ms']:.2f} ms | "
            f"PyTorch 할당 피크 "
            f"{row['torch_peak_allocated_gib']:.2f} GiB | "
            f"B8 대비 예측 차이 "
            f"{row['train32_prediction_mae_vs_b8']:.6f}",
            flush=True,
        )
    else:
        print(f"B{row['batch']}: {row['status']}", flush=True)

save("COMPLETED.json", {"completed": True, "pilot_only": True})
print("결과 폴더:", out, flush=True)
