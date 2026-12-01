import json
import os
import pickle
from pathlib import Path

import lmdb
import numpy as np
import rebel
import torch
from scipy.stats import spearmanr
from transformers import AutoTokenizer

root = Path("/home/<user>/npu-data/bio-model")
out_dir = root / "results/esm2-8m-npu-test"
out_dir.mkdir(parents=True, exist_ok=True)

def metrics(y, pred):
    return {
        "spearman": float(spearmanr(y, pred).statistic),
        "mae": float(np.mean(np.abs(y - pred))),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
    }

with (root / "results/esm2-8m-ridge.pkl").open("rb") as f:
    predictor = pickle.load(f)

# 현재 NPU 서버 환경에서 GPU 특징을 다시 예측합니다.
gpu_files = sorted(
    (root / "results/gpu-reference/test").glob("*.npz")
)
if not gpu_files:
    raise RuntimeError("GPU 기준 임베딩 파일이 없습니다.")

gpu_x, gpu_y, gpu_ids = [], [], []
for path in gpu_files:
    with np.load(path) as data:
        gpu_x.append(data["embeddings"])
        gpu_y.append(data["targets"])
        gpu_ids.append(data["indices"])

gpu_x = np.concatenate(gpu_x).astype(np.float64)
gpu_y = np.concatenate(gpu_y).astype(np.float64)
gpu_ids = np.concatenate(gpu_ids)

if not np.array_equal(gpu_ids, np.arange(27217)):
    raise RuntimeError("GPU 기준 데이터가 누락되거나 중복됐습니다.")

with np.load(
    root / "results/gpu-reference/esm2-8m-test-predictions.npz"
) as data:
    original_gpu_pred = data["predictions"].astype(np.float64)
    original_gpu_y = data["targets"].astype(np.float64)

if not np.array_equal(gpu_y, original_gpu_y):
    raise RuntimeError("GPU 기준 정답 순서가 일치하지 않습니다.")

gpu_pred = predictor.predict(gpu_x)
env_difference = float(
    np.max(np.abs(gpu_pred - original_gpu_pred))
)
print("동일 GPU 특징의 환경 간 예측 최대차:", env_difference, flush=True)

if not np.allclose(
    gpu_pred, original_gpu_pred, rtol=1e-8, atol=1e-8
):
    raise RuntimeError("예측 환경 차이를 먼저 확인해야 합니다.")

tokenizer = AutoTokenizer.from_pretrained(root / "models/esm2-8m")
runtime = rebel.Runtime(
    str(root / "compiled/esm2-8m-b1-l256.rbln"),
    tensor_type="pt"
)

env = lmdb.open(
    str(root / "datasets/fluorescence/fluorescence_test.lmdb"),
    readonly=True, lock=False, readahead=False
)

with env.begin() as txn:
    count = pickle.loads(txn.get(b"num_examples"))

if count != len(gpu_y):
    raise RuntimeError("GPU와 NPU 시험 데이터 개수가 다릅니다.")

chunk_size = 256

for start in range(0, count, chunk_size):
    end = min(start + chunk_size, count)
    path = out_dir / f"{start:06d}-{end:06d}.npz"

    if path.exists():
        print(f"{end}/{count} 저장 완료분 건너뜀", flush=True)
        continue

    with env.begin() as txn:
        items = [
            pickle.loads(txn.get(str(i).encode()))
            for i in range(start, end)
        ]

    vectors, targets = [], []

    for item in items:
        sequence = item["primary"]
        inputs = tokenizer(
            sequence,
            padding="max_length",
            max_length=256,
            truncation=False,
            return_special_tokens_mask=True,
            return_tensors="pt"
        )
        residue_mask = (
            inputs["attention_mask"].bool()
            & ~inputs.pop("special_tokens_mask").bool()
        )

        if residue_mask.sum().item() != len(sequence):
            raise RuntimeError("서열 길이와 잔기 토큰 수가 다릅니다.")

        with torch.inference_mode():
            hidden = runtime(
                inputs["input_ids"], inputs["attention_mask"]
            )
            if isinstance(hidden, (tuple, list)):
                hidden = hidden[0]
            hidden = torch.as_tensor(hidden).cpu()

            if tuple(hidden.shape) != (1, 256, 320):
                raise RuntimeError(f"예상과 다른 출력: {hidden.shape}")

            embedding = (
                (hidden * residue_mask.unsqueeze(-1)).sum(dim=1)
                / residue_mask.sum(dim=1, keepdim=True)
            )

        vector = embedding.numpy()[0]
        if not np.isfinite(vector).all():
            raise RuntimeError("NPU 특징에 NaN 또는 무한대가 있습니다.")

        vectors.append(vector)
        targets.append(float(item["log_fluorescence"][0]))

    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as f:
        np.savez_compressed(
            f,
            embeddings=np.asarray(vectors),
            targets=np.asarray(targets, dtype=np.float32),
            indices=np.arange(start, end)
        )
    os.replace(temporary, path)
    print(f"{end}/{count} NPU 처리 완료", flush=True)

env.close()

npu_x, npu_y, npu_ids = [], [], []
for path in sorted(out_dir.glob("*.npz")):
    with np.load(path) as data:
        npu_x.append(data["embeddings"])
        npu_y.append(data["targets"])
        npu_ids.append(data["indices"])

npu_x = np.concatenate(npu_x).astype(np.float64)
npu_y = np.concatenate(npu_y).astype(np.float64)
npu_ids = np.concatenate(npu_ids)

if not np.array_equal(npu_ids, gpu_ids):
    raise RuntimeError("GPU와 NPU 샘플 순서가 다릅니다.")
if not np.array_equal(npu_y, gpu_y):
    raise RuntimeError("GPU와 NPU 정답이 다릅니다.")

npu_pred = predictor.predict(npu_x)

result = {
    "model": "esm2-8m",
    "samples": int(count),
    "input_length": 256,
    "gpu_extraction_batch": 8,
    "npu_extraction_batch": 1,
    "predictor_environment_max_difference": env_difference,
    "gpu": metrics(gpu_y, gpu_pred),
    "npu": metrics(npu_y, npu_pred),
    "npu_minus_gpu_spearman": float(
        spearmanr(npu_y, npu_pred).statistic
        - spearmanr(gpu_y, gpu_pred).statistic
    ),
    "prediction_mean_absolute_difference": float(
        np.mean(np.abs(npu_pred - gpu_pred))
    ),
    "prediction_max_absolute_difference": float(
        np.max(np.abs(npu_pred - gpu_pred))
    ),
}

result_path = root / "results/esm2-8m-gpu-npu-quality.json"
result_path.write_text(json.dumps(result, indent=2))

np.savez_compressed(
    root / "results/esm2-8m-npu-test-predictions.npz",
    targets=npu_y,
    predictions=npu_pred
)

print("\nGPU·NPU 평가 완료", flush=True)
print(json.dumps(result, indent=2), flush=True)
print("결과 저장:", result_path, flush=True)
