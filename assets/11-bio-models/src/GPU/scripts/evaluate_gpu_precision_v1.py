import hashlib
import json
import os
import pickle
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import lmdb
import numpy as np
import torch
from scipy.stats import spearmanr
from transformers import AutoTokenizer, EsmModel

root = Path("/home/<user>/gpu-data/bio-model")
out = root / "results/v1/full-test"
out.mkdir(parents=True, exist_ok=True)

torch.manual_seed(0)
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

if not torch.cuda.is_available():
    raise SystemExit("GPU를 사용할 수 없습니다.")

model_dir = root / "models/esm2-8m"
predictor_path = root / "results/esm2-8m-ridge.pkl"

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

with predictor_path.open("rb") as f:
    predictor = pickle.load(f)

tokenizer = AutoTokenizer.from_pretrained(model_dir)

env = lmdb.open(
    str(root / "datasets/fluorescence/fluorescence_test.lmdb"),
    readonly=True,
    lock=False,
    readahead=False,
    max_readers=1,
)

with env.begin() as txn:
    count = pickle.loads(txn.get(b"num_examples"))
    items = [
        pickle.loads(txn.get(str(i).encode()))
        for i in range(count)
    ]
env.close()

sequences = [item["primary"] for item in items]
targets = np.asarray(
    [float(item["log_fluorescence"][0]) for item in items],
    dtype=np.float64,
)
indices = np.arange(count, dtype=np.int64)

# すべての設定で同じ入力を使用します。
tokens = tokenizer(
    sequences,
    padding="max_length",
    max_length=256,
    truncation=False,
    return_special_tokens_mask=True,
    return_tensors="pt",
)

if tuple(tokens["input_ids"].shape) != (count, 256):
    raise RuntimeError("予想と異なる入力サイズです。")

residue_mask = (
    tokens["attention_mask"].bool()
    & ~tokens["special_tokens_mask"].bool()
)

configs = [
    ("fp16", torch.float16),
    ("bf16", torch.bfloat16),
]

for precision, dtype in configs:
    result_path = out / f"gpu-{precision}-b8-metrics.json"
    prediction_path = out / f"gpu-{precision}-b8-predictions.npz"

    if result_path.exists() or prediction_path.exists():
        raise SystemExit(
            f"既存の結果を上書きしません: {precision}"
        )

    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        print("BF16 미지원: 건너뜁니다.", flush=True)
        continue

    started = datetime.now(timezone.utc).isoformat()
    model = EsmModel.from_pretrained(
        model_dir, add_pooling_layer=False
    ).eval().to(device="cuda", dtype=dtype)

    embeddings = []
    start_time = time.perf_counter()

    with torch.inference_mode():
        for start in range(0, count, 8):
            end = min(start + 8, count)

            inputs = {
                name: tokens[name][start:end].to("cuda")
                for name in ("input_ids", "attention_mask")
            }

            hidden = (
                model(**inputs).last_hidden_state
                .float().cpu().numpy()
            )
            mask = residue_mask[start:end].numpy()

            pooled = (
                (hidden * mask[..., None]).sum(axis=1)
                / mask.sum(axis=1, keepdims=True)
            ).astype(np.float64)

            if not np.isfinite(pooled).all():
                raise RuntimeError(
                    f"{precision}: 비정상 임베딩 발견, 위치 {start}"
                )

            embeddings.append(pooled)

            if end % 1024 == 0 or end == count:
                print(
                    f"{precision}: {end}/{count} 처리 완료",
                    flush=True,
                )

    elapsed = time.perf_counter() - start_time
    embeddings = np.concatenate(embeddings, axis=0)
    predictions = predictor.predict(embeddings)

    if not np.isfinite(predictions).all():
        raise RuntimeError("예측값에 비정상 값이 있습니다.")

    errors = predictions - targets

    result = {
        "device": "gpu",
        "precision_mode": "explicit model dtype; no autocast",
        "precision": precision,
        "batch_size": 8,
        "last_batch_size": count % 8 or 8,
        "samples": count,
        "input_length": 256,
        "spearman": float(
            spearmanr(targets, predictions).statistic
        ),
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "predictor": "fixed FP32-feature-trained scaler and Ridge",
        "predictor_sha256": sha256(predictor_path),
        "pooling": "host mean; exclude padding and special tokens",
        "extraction_wall_seconds": elapsed,
        "timing_note": (
            "includes transfer, pooling and progress output; "
            "not comparable to isolated inference benchmarks"
        ),
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0),
        "cuda_visible_devices": os.environ.get(
            "CUDA_VISIBLE_DEVICES"
        ),
        "torch": torch.__version__,
        "script_sha256": sha256(Path(__file__)),
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }

    np.savez_compressed(
        prediction_path,
        indices=indices,
        targets=targets,
        embeddings=embeddings,
        predictions=predictions,
    )
    result_path.write_text(json.dumps(result, indent=2))

    print(json.dumps(result, indent=2), flush=True)
    print("결과 저장:", result_path, flush=True)

    del model
    torch.cuda.empty_cache()

print("GPU 저정밀 전체 test 평가 완료", flush=True)
