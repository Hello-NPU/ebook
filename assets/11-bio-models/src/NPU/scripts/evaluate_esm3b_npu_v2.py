import shutil
import fcntl
import hashlib
import json
import pickle
import socket
import subprocess
import traceback
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import lmdb
import numpy as np
import rebel
import torch
from scipy.stats import spearmanr
from transformers import AutoTokenizer

ROOT = Path("/home/<user>/npu-data/bio-model")
BASE = ROOT / "results/v2/esm2-3b"
REFERENCE = BASE / "gpu-reference"
CHECK = BASE / "npu-b8-check-20261117-103430-650983"
MODEL = ROOT / "models/esm2-3b"
ARTIFACT = (
    ROOT / "compiled"
    / "esm2-3b-b8-l256-20261117-103430-650983.rbln"
)
BATCH = 8
LENGTH = 256

lock = (BASE / ".npu-full.lock").open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("3B NPU 전체 평가가 이미 실행 중입니다.")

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

def metrics(targets, predictions):
    error = predictions - targets
    return {
        "spearman": float(spearmanr(targets, predictions).statistic),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "samples": len(targets),
    }

if shutil.disk_usage(ROOT).free < 6 * 1024**3:
    raise SystemExit("디스크 여유가 6GiB 미만이라 시작하지 않습니다.")
before = state()
if before.get("contexts"):
    raise SystemExit("NPU 컨텍스트가 있습니다. 다른 작업을 확인하세요.")
if not (CHECK / "COMPLETED.json").is_file():
    raise SystemExit("NPU 수치 검증 완료 기록이 없습니다.")

check_summary = json.loads((CHECK / "summary.json").read_text())
check_manifest = json.loads((CHECK / "manifest.json").read_text())
if sha(ARTIFACT) != check_summary["artifact_sha256"]:
    raise RuntimeError("컴파일 산출물 해시 불일치")
model_files = json.loads(
    (BASE / "download-file-hashes.json").read_text()
)
for name, expected_file in model_files.items():
    if sha(MODEL / name) != expected_file["sha256"]:
        raise RuntimeError(f"모델 파일 해시 불일치: {name}")

transfer_manifest = json.loads(
    (BASE / "gpu-reference-for-npu-3b-hashes.json").read_text()
)
for name, expected in transfer_manifest.items():
    if sha(REFERENCE / name) != expected["sha256"]:
        raise RuntimeError(f"GPU 기준 파일 해시 불일치: {name}")

gpu = {}
for precision in ("fp32", "fp16"):
    with np.load(
        REFERENCE / f"gpu-{precision}-b8-predictions.npz",
        allow_pickle=False,
    ) as data:
        gpu[precision] = {
            key: data[key].copy()
            for key in ("indices", "targets", "predictions")
        }

indices = gpu["fp32"]["indices"]
targets = gpu["fp32"]["targets"]
if not np.array_equal(indices, np.arange(27217)):
    raise RuntimeError("GPU 기준 샘플 순서가 예상과 다릅니다.")
for precision in ("fp32", "fp16"):
    if not np.array_equal(gpu[precision]["indices"], indices):
        raise RuntimeError("GPU 기준 indices 불일치")
    if not np.array_equal(gpu[precision]["targets"], targets):
        raise RuntimeError("GPU 기준 targets 불일치")

predictor_path = REFERENCE / "ridge.pkl"
predictor_hash = sha(predictor_path)
if predictor_hash != (
    "51c0601ea85532d9623d3c5a2d78576b4a999cc29ee30c6db3e814fc82ddb03c"
):
    raise RuntimeError("예상과 다른 Ridge입니다.")
with predictor_path.open("rb") as f:
    predictor = pickle.load(f)

dataset = ROOT / "datasets/fluorescence/fluorescence_test.lmdb"
env = lmdb.open(
    str(dataset), readonly=True, lock=False, readahead=False
)
with env.begin() as txn:
    count = pickle.loads(txn.get(b"num_examples"))
    if count != 27217:
        raise RuntimeError(f"예상과 다른 test 개수: {count}")
    items = [
        pickle.loads(txn.get(str(i).encode()))
        for i in range(count)
    ]
env.close()

actual_targets = np.asarray(
    [float(item["log_fluorescence"][0]) for item in items],
    dtype=np.float64,
)
if not np.array_equal(actual_targets, targets):
    raise RuntimeError("LMDB 정답 또는 샘플 순서가 GPU 기준과 다릅니다.")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL, local_files_only=True
)
torch.set_num_threads(4)

stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
out = BASE / f"npu-full-{stamp}"
out.mkdir(exist_ok=False)

def save(name, value):
    (out / name).write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

save("manifest.json", {
    "model": "esm2-3b",
    "revision": "476b639933c8baad5ad09a60ac1a87f987b656fc",
    "host": socket.gethostname(),
    "device": "npu",
    "batch": BATCH,
    "length": LENGTH,
    "samples": count,
    "artifact": str(ARTIFACT),
    "artifact_sha256": check_summary["artifact_sha256"],
    "model_file_hashes": model_files,
    "predictor_sha256": predictor_hash,
    "dataset_sha256": sha(dataset / "data.mdb"),
    "script_sha256": sha(Path(__file__)),
    "torch": torch.__version__,
    "rebel_compiler": version("rebel-compiler"),
    "internal_compute_precision": "unverified",
    "pooling": "host FP32 masked sum / integer residue count; then float64",
    "last_batch": "repeat final sequence to B8; discard extras",
    "predictor": "same GPU-trained Ridge; no refitting",
    "before_device_state": before,
})

print("결과 폴더:", out, flush=True)

try:
    if state().get("contexts"):
        raise RuntimeError("다른 NPU 컨텍스트가 생겨 실행을 중단합니다.")
    runtime = rebel.Runtime(str(ARTIFACT), tensor_type="pt")
    feature_parts = []
    input_digest = hashlib.sha256()

    for start in range(0, count, BATCH):
        if start % 512 == 0:
            if shutil.disk_usage(ROOT).free < 2 * 1024**3:
                raise RuntimeError("디스크 여유가 2GiB 미만이라 중단합니다.")
        stop = min(start + BATCH, count)
        valid_count = stop - start
        sequences = [
            item["primary"] for item in items[start:stop]
        ]
        sequences += [sequences[-1]] * (BATCH - valid_count)

        inputs = tokenizer(
            sequences,
            padding="max_length",
            max_length=LENGTH,
            truncation=False,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )
        ids = inputs["input_ids"]
        attention = inputs["attention_mask"]
        if tuple(ids.shape) != (BATCH, LENGTH):
            raise RuntimeError("입력 길이 또는 배치 크기 불일치")
        mask = (
            attention.bool()
            & ~inputs["special_tokens_mask"].bool()
        ).numpy()
        if not mask.any(axis=1).all():
            raise RuntimeError("빈 잔기 마스크")

        for value in (ids.numpy(), attention.numpy(), mask):
            input_digest.update(value[:valid_count].tobytes())

        output = runtime(ids, attention)
        if isinstance(output, (tuple, list)):
            output = output[0]
        if not isinstance(output, torch.Tensor):
            output = torch.as_tensor(output)
        hidden = output.detach().cpu().float().numpy()

        if hidden.shape != (BATCH, LENGTH, 2560):
            raise RuntimeError(f"출력 크기 불일치: {hidden.shape}")
        if not np.isfinite(hidden).all():
            raise RuntimeError("hidden에 NaN/Inf가 있습니다.")

        embedding = (
            (hidden * mask[..., None]).sum(axis=1)
            / mask.sum(axis=1, keepdims=True)
        ).astype(np.float64)
        feature_parts.append(embedding[:valid_count])

        if stop % 512 == 0 or stop == count:
            print(f"3B NPU B8: {stop}/{count}", flush=True)

    embeddings = np.concatenate(feature_parts)
    predictions = predictor.predict(embeddings)
    if (
        embeddings.shape != (count, 2560)
        or predictions.shape != targets.shape
        or not np.isfinite(predictions).all()
    ):
        raise RuntimeError("최종 특징 또는 예측 확인 필요")

    result = {
        "model": "esm2-3b",
        "device": "npu",
        "batch": BATCH,
        "length": LENGTH,
        "npu": metrics(targets, predictions),
        "internal_compute_precision": "unverified",
    }
    for precision in ("fp32", "fp16"):
        reference_predictions = gpu[precision]["predictions"]
        reference_metrics = metrics(targets, reference_predictions)
        result[f"gpu_{precision}"] = reference_metrics
        result[f"comparison_vs_gpu_{precision}"] = {
            "delta_spearman": (
                result["npu"]["spearman"]
                - reference_metrics["spearman"]
            ),
            "prediction_mae": float(
                np.abs(predictions - reference_predictions).mean()
            ),
            "prediction_max_difference": float(
                np.abs(predictions - reference_predictions).max()
            ),
        }

    np.savez_compressed(
        out / "npu-b8-predictions.npz",
        indices=indices,
        targets=targets,
        predictions=predictions,
        embeddings=embeddings,
    )
    save("results.json", result)
    save("input-audit.json", {
        "input_tensor_sha256": input_digest.hexdigest(),
        "layout": "per batch: valid input_ids, attention_mask, residue_mask",
    })
    save("loaded-device-state.json", state())
    save("COMPLETED.json", {
        "completed": True,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    })
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print("3B NPU 전체 평가 완료:", out, flush=True)

except Exception:
    save("FAILED.json", {
        "traceback": traceback.format_exc(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    })
    raise
