import hashlib
import json
import os
import pickle
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import lmdb
import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel

ROOT = Path("/home/<user>/gpu-data/bio-model")
MODEL_DIR = ROOT / "models/esm2-650m"
SOURCE_PATH = ROOT / "results/v2/esm2-650m/model-source.json"

BATCH = 8
LENGTH = 256
SAMPLES = 32

stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
OUT = ROOT / "results/v2/esm2-650m" / f"gpu-check-{stamp}"
OUT.mkdir(parents=True, exist_ok=False)

source = json.loads(SOURCE_PATH.read_text(encoding="utf-8"))
if not source.get("download_complete"):
    raise RuntimeError("모델 다운로드 완료 기록이 없습니다.")

if not torch.cuda.is_available():
    raise RuntimeError("GPU를 사용할 수 없습니다.")

torch.set_num_threads(4)
torch.manual_seed(20261117)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def tensor_hash(arrays):
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(json.dumps(list(array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()

def read_examples(split, count):
    path = ROOT / "datasets/fluorescence" / f"fluorescence_{split}.lmdb"
    env = lmdb.open(
        str(path), readonly=True, lock=False,
        readahead=False, max_readers=1,
    )
    try:
        with env.begin() as txn:
            total = pickle.loads(txn.get(b"num_examples"))
            if total < count:
                raise RuntimeError(f"{split} 표본이 부족합니다.")
            return [
                pickle.loads(txn.get(str(i).encode()))
                for i in range(count)
            ]
    finally:
        env.close()

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR, local_files_only=True
)

def make_inputs(items):
    sequences = [item["primary"] for item in items]

    unpadded = tokenizer(
        sequences, padding=False, truncation=False
    )["input_ids"]

    if max(map(len, unpadded)) > LENGTH:
        raise RuntimeError("길이 256을 넘는 입력이 있습니다.")

    encoded = tokenizer(
        sequences,
        padding="max_length",
        max_length=LENGTH,
        truncation=False,
        return_special_tokens_mask=True,
        return_tensors="pt",
    )

    residue_mask = (
        encoded["attention_mask"].bool()
        & ~encoded["special_tokens_mask"].bool()
    )

    arrays = {
        "idx": np.arange(len(items), dtype=np.int64),
        "input_ids": encoded["input_ids"].numpy(),
        "attention_mask": encoded["attention_mask"].numpy(),
        "residue_mask": residue_mask.numpy(),
        "targets": np.asarray([
            float(item["log_fluorescence"][0])
            for item in items
        ], dtype=np.float64),
    }

    return sequences, arrays

print("1. 공통 입력 준비", flush=True)

# 기존 소표본 검증과 연결하기 위한 test 0~31번.
test_sequences, test_arrays = make_inputs(
    read_examples("test", SAMPLES)
)
test_path = OUT / "common-test-32.npz"
np.savez_compressed(test_path, **test_arrays)

# 이후 성능 측정에 사용할 train 0~255번.
train_sequences, train_arrays = make_inputs(
    read_examples("train", 256)
)
train_path = OUT / "common-train-256.npz"
np.savez_compressed(train_path, **train_arrays)

sequence_records = {
    "test": [
        {
            "idx": i,
            "length_aa": len(seq),
            "sequence_sha256": hashlib.sha256(seq.encode()).hexdigest(),
        }
        for i, seq in enumerate(test_sequences)
    ],
    "train": [
        {
            "idx": i,
            "length_aa": len(seq),
            "sequence_sha256": hashlib.sha256(seq.encode()).hexdigest(),
        }
        for i, seq in enumerate(train_sequences)
    ],
}

(OUT / "sequence-manifest.json").write_text(
    json.dumps(sequence_records, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("2. 650M GPU FP32 로드", flush=True)

model = EsmModel.from_pretrained(
    MODEL_DIR,
    local_files_only=True,
    add_pooling_layer=False,
).eval().to(device="cuda", dtype=torch.float32)

ids = torch.from_numpy(test_arrays["input_ids"])
attention = torch.from_numpy(test_arrays["attention_mask"])
mask = test_arrays["residue_mask"].astype(bool)

def extract():
    outputs = []
    with torch.inference_mode():
        for start in range(0, SAMPLES, BATCH):
            hidden = model(
                input_ids=ids[start:start+BATCH].to("cuda"),
                attention_mask=attention[start:start+BATCH].to("cuda"),
                return_dict=False,
            )[0]

            outputs.append(
                hidden.to(dtype=torch.float32).cpu().numpy()
            )

    torch.cuda.synchronize()
    result = np.concatenate(outputs)

    if result.shape != (SAMPLES, LENGTH, 1280):
        raise RuntimeError(f"예상과 다른 출력: {result.shape}")
    if not np.isfinite(result).all():
        raise RuntimeError("출력에 NaN 또는 Inf가 있습니다.")

    return result

def pool(hidden):
    # 두 정밀도에 같은 FP64 호스트 평균을 적용합니다.
    values = hidden.astype(np.float64)
    weights = mask[..., None].astype(np.float64)
    return (
        (values * weights).sum(axis=1)
        / weights.sum(axis=1)
    )

print("3. GPU FP32 동일 입력 2회 실행", flush=True)
fp32_a = extract()
fp32_b = extract()
fp32_embeddings = pool(fp32_a)

np.savez_compressed(
    OUT / "gpu-fp32-b8.npz",
    hidden=fp32_a,
    embeddings=fp32_embeddings,
    idx=test_arrays["idx"],
    targets=test_arrays["targets"],
)

print("4. GPU FP16으로 변환 후 동일 입력 2회 실행", flush=True)
model = model.to(dtype=torch.float16)
fp16_a = extract()
fp16_b = extract()
fp16_embeddings = pool(fp16_a)

np.savez_compressed(
    OUT / "gpu-fp16-b8.npz",
    hidden=fp16_a,
    embeddings=fp16_embeddings,
    idx=test_arrays["idx"],
    targets=test_arrays["targets"],
)

difference = np.abs(
    fp32_a[mask].astype(np.float64)
    - fp16_a[mask].astype(np.float64)
)

cosine = (
    (fp32_embeddings * fp16_embeddings).sum(axis=1)
    / (
        np.linalg.norm(fp32_embeddings, axis=1)
        * np.linalg.norm(fp16_embeddings, axis=1)
    )
)

gpu_properties = torch.cuda.get_device_properties(0)

result = {
    "model_id": source["model_id"],
    "revision": source["revision"],
    "host": socket.gethostname(),
    "gpu_name": torch.cuda.get_device_name(0),
    "gpu_uuid": str(getattr(gpu_properties, "uuid", "未取得")).replace(
        "未取得", "조회 불가"
    ),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "batch": BATCH,
    "length": LENGTH,
    "samples": SAMPLES,
    "output_shape": list(fp32_a.shape),
    "fp32_all_finite": bool(np.isfinite(fp32_a).all()),
    "fp16_all_finite": bool(np.isfinite(fp16_a).all()),
    "fp32_repeat_bitwise_equal": bool(np.array_equal(fp32_a, fp32_b)),
    "fp32_repeat_max_difference": float(
        np.max(np.abs(
            fp32_a.astype(np.float64) - fp32_b.astype(np.float64)
        ))
    ),
    "fp16_repeat_bitwise_equal": bool(np.array_equal(fp16_a, fp16_b)),
    "fp16_repeat_max_difference": float(
        np.max(np.abs(
            fp16_a.astype(np.float64) - fp16_b.astype(np.float64)
        ))
    ),
    "fp16_residue_hidden_mae_vs_fp32": float(difference.mean()),
    "fp16_residue_hidden_max_error_vs_fp32": float(difference.max()),
    "fp16_embedding_mean_cosine_vs_fp32": float(cosine.mean()),
    "fp16_embedding_min_cosine_vs_fp32": float(cosine.min()),
    "pooling": "host float64 mean; exclude padding and special tokens",
    "test_input_tensor_sha256": tensor_hash(test_arrays),
    "train_input_tensor_sha256": tensor_hash(train_arrays),
    "test_input_file_sha256": sha256_file(test_path),
    "train_input_file_sha256": sha256_file(train_path),
    "model_sha256": sha256_file(MODEL_DIR / "model.safetensors"),
    "script_sha256": sha256_file(Path(__file__)),
    "torch": torch.__version__,
    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    "note": (
        "numerical check only; no Ridge, no full-test metrics, "
        "no speed or energy conclusion"
    ),
}

(OUT / "summary.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

(OUT / "COMPLETED.json").write_text(
    json.dumps({"completed": True}, indent=2),
    encoding="utf-8",
)

print("\n=== 650M GPU 数値検証 완료 ===".replace("数値検証", "수치 검증"))
print(json.dumps(result, indent=2, ensure_ascii=False))
print("\n결과 폴더:", OUT)
