import hashlib
import json
import os
import pickle
import platform
import socket
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import lmdb
import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel

root = Path("/home/<user>/gpu-data/bio-model")
out = root / "results/v1/numerics-32"
out.mkdir(parents=True, exist_ok=True)

if (out / "manifest.json").exists():
    raise SystemExit(
        "이미 완료된 결과가 있습니다. 덮어쓰지 않도록 종료합니다."
    )

started = datetime.now(timezone.utc).isoformat()
torch.manual_seed(0)
torch.set_num_threads(4)

# GPU FP32 기준에서는 TF32를 사용하지 않습니다.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

if not torch.cuda.is_available():
    raise SystemExit("GPU를 사용할 수 없습니다.")

model_dir = root / "models/esm2-8m"
tokenizer = AutoTokenizer.from_pretrained(model_dir)

env = lmdb.open(
    str(root / "datasets/fluorescence/fluorescence_test.lmdb"),
    readonly=True,
    lock=False,
    readahead=False,
    max_readers=1,
)

with env.begin() as txn:
    items = [
        pickle.loads(txn.get(str(i).encode()))
        for i in range(32)
    ]
env.close()

sequences = [item["primary"] for item in items]
targets = np.asarray(
    [float(item["log_fluorescence"][0]) for item in items],
    dtype=np.float64,
)

tokens = tokenizer(
    sequences,
    padding="max_length",
    max_length=256,
    truncation=False,
    return_special_tokens_mask=True,
    return_tensors="pt",
)

if tuple(tokens["input_ids"].shape) != (32, 256):
    raise RuntimeError("예상과 다른 입력 크기입니다.")

residue_mask = (
    tokens["attention_mask"].bool()
    & ~tokens["special_tokens_mask"].bool()
)

# NPU에도 이 파일의 입력을 그대로 사용합니다.
input_path = out / "common-inputs.npz"
np.savez_compressed(
    input_path,
    input_ids=tokens["input_ids"].numpy(),
    attention_mask=tokens["attention_mask"].numpy(),
    residue_mask=residue_mask.numpy(),
    targets=targets,
    indices=np.arange(32, dtype=np.int64),
    sequences=np.asarray(sequences),
)

with (root / "results/esm2-8m-ridge.pkl").open("rb") as f:
    predictor = pickle.load(f)

mask = residue_mask.numpy()
rows = []

def execute(model, device, batch):
    chunks = []
    with torch.inference_mode():
        for start in range(0, 32, batch):
            inputs = {
                name: tokens[name][start:start + batch].to(device)
                for name in ("input_ids", "attention_mask")
            }
            hidden = model(**inputs).last_hidden_state
            chunks.append(hidden.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)

def pool(hidden):
    # 모든 장치의 결과를 같은 호스트 코드로 풀링합니다.
    return (
        (hidden * mask[..., None]).sum(axis=1)
        / mask.sum(axis=1, keepdims=True)
    ).astype(np.float64)

print("CPU FP32 기준 계산", flush=True)
cpu_model = EsmModel.from_pretrained(
    model_dir, add_pooling_layer=False
).eval()

cpu_hidden = execute(cpu_model, "cpu", 8)
cpu_embeddings = pool(cpu_hidden)

if not np.isfinite(cpu_hidden).all():
    raise RuntimeError("CPU 기준 출력에 비정상 값이 있습니다.")

np.savez_compressed(
    out / "cpu-fp32-b8.npz",
    hidden=cpu_hidden,
    embeddings=cpu_embeddings,
    predictions=predictor.predict(cpu_embeddings),
)
del cpu_model

configs = [
    ("fp32", torch.float32),
    ("fp16", torch.float16),
    ("bf16", torch.bfloat16),
]

for precision, dtype in configs:
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        print("BF16 미지원: 건너뜁니다.", flush=True)
        continue

    # 각 정밀도에서 원본 FP32 가중치를 새로 읽습니다.
    model = EsmModel.from_pretrained(
        model_dir, add_pooling_layer=False
    ).eval().to(device="cuda", dtype=dtype)

    for batch in (1, 8):
        print(
            f"GPU {precision}, batch {batch}: 같은 입력 2회 실행",
            flush=True,
        )

        first = execute(model, "cuda", batch)
        second = execute(model, "cuda", batch)

        if not (
            np.isfinite(first).all()
            and np.isfinite(second).all()
        ):
            raise RuntimeError(
                f"{precision}, batch {batch}: 비정상 출력"
            )

        embeddings = pool(first)
        predictions = predictor.predict(embeddings)

        difference = np.abs(
            first[mask].astype(np.float64)
            - cpu_hidden[mask].astype(np.float64)
        )

        reference = cpu_embeddings
        denominator = (
            np.linalg.norm(embeddings, axis=1)
            * np.linalg.norm(reference, axis=1)
        )
        cosine = (
            (embeddings * reference).sum(axis=1)
            / np.maximum(denominator, 1e-30)
        )

        row = {
            "device": "gpu",
            "precision": precision,
            "batch": batch,
            "samples": 32,
            "input_length": 256,
            "repeat_bitwise_equal": bool(
                np.array_equal(first, second)
            ),
            "repeat_max_absolute_difference": float(
                np.abs(first - second).max()
            ),
            "residue_hidden_mae_vs_cpu_fp32": float(
                difference.mean()
            ),
            "residue_hidden_max_error_vs_cpu_fp32": float(
                difference.max()
            ),
            "embedding_mean_cosine_vs_cpu_fp32": float(
                cosine.mean()
            ),
            "prediction_mae_vs_cpu_fp32": float(
                np.abs(
                    predictions
                    - predictor.predict(cpu_embeddings)
                ).mean()
            ),
        }
        rows.append(row)

        np.savez_compressed(
            out / f"gpu-{precision}-b{batch}.npz",
            hidden=first,
            embeddings=embeddings,
            predictions=predictions,
        )
        print(json.dumps(row, indent=2), flush=True)

    del model
    torch.cuda.empty_cache()

(out / "gpu-summary.json").write_text(
    json.dumps(rows, indent=2)
)

manifest = {
    "started_utc": started,
    "finished_utc": datetime.now(timezone.utc).isoformat(),
    "host": socket.gethostname(),
    "python": platform.python_version(),
    "torch": version("torch"),
    "transformers": version("transformers"),
    "numpy": version("numpy"),
    "gpu": torch.cuda.get_device_name(0),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
    "input_sha256": hashlib.sha256(
        input_path.read_bytes()
    ).hexdigest(),
    "samples": "test split indices 0 through 31",
    "pooling": "mean over residues; exclude padding and special tokens",
    "gpu_precision_mode": "explicit model dtype; no autocast; TF32 disabled",
    "purpose": "numerical comparison; not a speed benchmark",
}
(out / "manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

print("완료:", out, flush=True)
