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
out_dir = root / "results/esm2-8m-npu-b8-test"
out_dir.mkdir(parents=True, exist_ok=True)

def metrics(y, pred):
    return {
        "spearman": float(spearmanr(y, pred).statistic),
        "mae": float(np.mean(np.abs(y - pred))),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
    }

with (root / "results/esm2-8m-ridge.pkl").open("rb") as f:
    predictor = pickle.load(f)

tokenizer = AutoTokenizer.from_pretrained(root / "models/esm2-8m")
runtime = rebel.Runtime(
    str(root / "compiled/esm2-8m-b8-l256.rbln"),
    tensor_type="pt"
)

env = lmdb.open(
    str(root / "datasets/fluorescence/fluorescence_test.lmdb"),
    readonly=True, lock=False, readahead=False
)
with env.begin() as txn:
    count = pickle.loads(txn.get(b"num_examples"))

batch_size = 8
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

    for offset in range(0, len(items), batch_size):
        batch = items[offset:offset + batch_size]
        real_count = len(batch)
        sequences = [item["primary"] for item in batch]

        # 마지막 배치의 빈칸은 채우고, 해당 출력은 버립니다.
        sequences += [sequences[-1]] * (batch_size - real_count)

        inputs = tokenizer(
            sequences,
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

        if residue_mask.sum(dim=1).tolist() != [
            len(s) for s in sequences
        ]:
            raise RuntimeError("서열 길이와 잔기 토큰 수가 다릅니다.")

        with torch.inference_mode():
            hidden = runtime(
                inputs["input_ids"], inputs["attention_mask"]
            )
            if isinstance(hidden, (tuple, list)):
                hidden = hidden[0]
            hidden = torch.as_tensor(hidden).cpu()

            if tuple(hidden.shape) != (8, 256, 320):
                raise RuntimeError(f"예상과 다른 출력: {hidden.shape}")

            embeddings = (
                (hidden * residue_mask.unsqueeze(-1)).sum(dim=1)
                / residue_mask.sum(dim=1, keepdim=True)
            )

        array = embeddings.numpy()[:real_count]
        if not np.isfinite(array).all():
            raise RuntimeError("임베딩에 NaN 또는 무한대가 있습니다.")

        vectors.append(array)
        targets.extend(
            float(item["log_fluorescence"][0])
            for item in batch
        )

    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as f:
        np.savez_compressed(
            f,
            embeddings=np.concatenate(vectors),
            targets=np.asarray(targets, dtype=np.float32),
            indices=np.arange(start, end)
        )
    os.replace(temporary, path)
    print(f"{end}/{count} NPU batch 8 처리 완료", flush=True)

env.close()

vectors, targets, indices = [], [], []
for path in sorted(out_dir.glob("*.npz")):
    with np.load(path) as data:
        vectors.append(data["embeddings"])
        targets.append(data["targets"])
        indices.append(data["indices"])

x = np.concatenate(vectors).astype(np.float64)
y = np.concatenate(targets).astype(np.float64)
ids = np.concatenate(indices)

if not np.array_equal(ids, np.arange(count)):
    raise RuntimeError("샘플이 누락되거나 중복됐습니다.")

prediction = predictor.predict(x)

with np.load(
    root / "results/gpu-reference/esm2-8m-test-predictions.npz"
) as data:
    gpu_y = data["targets"].astype(np.float64)
    gpu_prediction = data["predictions"].astype(np.float64)

with np.load(
    root / "results/esm2-8m-npu-test-predictions.npz"
) as data:
    b1_y = data["targets"].astype(np.float64)
    b1_prediction = data["predictions"].astype(np.float64)

if not np.array_equal(y, gpu_y) or not np.array_equal(y, b1_y):
    raise RuntimeError("비교 데이터의 정답 순서가 다릅니다.")

result = {
    "model": "esm2-8m",
    "samples": int(count),
    "input_length": 256,
    "gpu_batch8": metrics(y, gpu_prediction),
    "npu_batch1": metrics(y, b1_prediction),
    "npu_batch8": metrics(y, prediction),
    "npu_b8_minus_gpu_spearman": float(
        spearmanr(y, prediction).statistic
        - spearmanr(y, gpu_prediction).statistic
    ),
    "npu_b8_vs_gpu_prediction_mae": float(
        np.mean(np.abs(prediction - gpu_prediction))
    ),
    "npu_b8_vs_b1_prediction_mae": float(
        np.mean(np.abs(prediction - b1_prediction))
    ),
}

np.savez_compressed(
    root / "results/esm2-8m-npu-b8-test-predictions.npz",
    targets=y,
    predictions=prediction
)

path = root / "results/esm2-8m-batch8-quality-comparison.json"
path.write_text(json.dumps(result, indent=2))

print("\n평가 완료", flush=True)
print(json.dumps(result, indent=2), flush=True)
print("결과 저장:", path, flush=True)
