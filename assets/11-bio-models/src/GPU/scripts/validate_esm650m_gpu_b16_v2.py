import fcntl
import hashlib
import json
import os
import pickle
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import lmdb
import numpy as np
import torch
from scipy.stats import spearmanr
from transformers import AutoTokenizer, EsmModel

ROOT = Path("/home/<user>/gpu-data/bio-model")
BASE = ROOT / "results/v2/esm2-650m"
QUALITY = BASE / "gpu-full-20261117-054130-817835"
REFERENCE = BASE / "gpu-check-20261117-052125-067700"
MODEL = ROOT / "models/esm2-650m"
UUID = "GPU-a5c04cd3-82f8-6f08-8237-6ca59159191f"

lock = (BASE / ".gpu-b16-validation.lock").open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("B16 검증이 이미 실행 중입니다.")

processes = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
     "--format=csv,noheader,nounits"],
    text=True,
)
for line in processes.splitlines():
    fields = [x.strip() for x in line.split(",")]
    if len(fields) == 2 and fields[0] == UUID:
        if int(fields[1]) != os.getpid():
            raise SystemExit(f"다른 GPU 계산 작업이 있습니다: PID {fields[1]}")

if not torch.cuda.is_available():
    raise SystemExit("GPU 사용 불가")
actual_uuid = str(torch.cuda.get_device_properties(0).uuid)
if actual_uuid.removeprefix("GPU-") != UUID.removeprefix("GPU-"):
    raise SystemExit("예상과 다른 GPU입니다.")

torch.set_num_threads(4)
torch.manual_seed(20261117)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

expected = json.loads((REFERENCE / "summary.json").read_text())
if sha(MODEL / "model.safetensors") != expected["model_sha256"]:
    raise RuntimeError("모델 해시 불일치")
if not (QUALITY / "COMPLETED.json").is_file():
    raise RuntimeError("기존 전체 평가 완료 기록이 없습니다.")

with (QUALITY / "ridge.pkl").open("rb") as f:
    predictor = pickle.load(f)

env = lmdb.open(
    str(ROOT / "datasets/fluorescence/fluorescence_valid.lmdb"),
    readonly=True, lock=False, readahead=False,
)
with env.begin() as txn:
    count = pickle.loads(txn.get(b"num_examples"))
    items = [
        pickle.loads(txn.get(str(i).encode()))
        for i in range(count)
    ]
env.close()
if count != 5362:
    raise RuntimeError(f"예상과 다른 검증 데이터 개수: {count}")

targets = np.array(
    [float(item["log_fluorescence"][0]) for item in items],
    dtype=np.float64,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
inputs = tokenizer(
    [item["primary"] for item in items],
    padding="max_length",
    max_length=256,
    truncation=False,
    return_special_tokens_mask=True,
    return_tensors="pt",
)
ids = inputs["input_ids"]
attention = inputs["attention_mask"]
residue = (
    attention.bool() & ~inputs["special_tokens_mask"].bool()
).numpy()
if not np.isfinite(targets).all() or not residue.any(axis=1).all():
    raise RuntimeError("정답 또는 잔기 마스크 확인 필요")

stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
out = BASE / f"gpu-b16-validation-{stamp}"
out.mkdir(exist_ok=False)

def save(name, value):
    (out / name).write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

input_digest = hashlib.sha256()
for array in (ids.numpy(), attention.numpy(), residue, targets):
    input_digest.update(str(array.dtype).encode())
    input_digest.update(str(array.shape).encode())
    input_digest.update(array.tobytes())

save("manifest.json", {
    "model": "esm2-650m",
    "precision": "fp16",
    "batches": [8, 16],
    "length": 256,
    "split": "valid",
    "samples": count,
    "gpu_uuid": UUID,
    "torch": torch.__version__,
    "model_sha256": expected["model_sha256"],
    "predictor_sha256": sha(QUALITY / "ridge.pkl"),
    "script_sha256": sha(Path(__file__)),
    "validation_input_sha256": input_digest.hexdigest(),
    "pooling": "host FP32 masked sum / integer residue count; then float64",
    "last_batch": "repeat final sequence to full batch; discard extras",
    "predictor": "existing frozen Ridge; no refitting",
    "purpose": "validation comparison; no test evaluation or energy measurement",
})

print("결과 폴더:", out, flush=True)
model = EsmModel.from_pretrained(
    MODEL, local_files_only=True, add_pooling_layer=False,
).eval().to("cuda", dtype=torch.float16)

predictions = {}
metrics = {}
with torch.inference_mode():
    for batch in (8, 16):
        parts = []
        for start in range(0, count, batch):
            stop = min(start + batch, count)
            indices = list(range(start, stop))
            indices += [indices[-1]] * (batch - len(indices))

            hidden = model(
                input_ids=ids[indices].to("cuda"),
                attention_mask=attention[indices].to("cuda"),
            ).last_hidden_state.float().cpu().numpy()

            if not np.isfinite(hidden).all():
                raise RuntimeError(f"B{batch}: hidden에 NaN/Inf가 있습니다.")
            mask = residue[indices]
            embedding = (
                (hidden * mask[..., None]).sum(axis=1)
                / mask.sum(axis=1, keepdims=True)
            ).astype(np.float64)
            parts.append(predictor.predict(embedding)[:stop-start])

            if stop % 512 == 0 or stop == count:
                print(f"B{batch} valid: {stop}/{count}", flush=True)

        pred = np.concatenate(parts)
        if pred.shape != targets.shape or not np.isfinite(pred).all():
            raise RuntimeError("예측 크기 또는 NaN/Inf 확인 필요")
        predictions[batch] = pred
        error = pred - targets
        metrics[f"b{batch}"] = {
            "spearman": float(spearmanr(targets, pred).statistic),
            "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt(np.mean(error**2))),
        }
        np.savez_compressed(
            out / f"gpu-fp16-b{batch}-valid-predictions.npz",
            indices=np.arange(count),
            targets=targets,
            predictions=pred,
        )

result = {
    "samples": count,
    "metrics": metrics,
    "b16_minus_b8": {
        key: metrics["b16"][key] - metrics["b8"][key]
        for key in ("spearman", "mae", "rmse")
    },
    "prediction_mae_b16_vs_b8": float(
        np.abs(predictions[16] - predictions[8]).mean()
    ),
    "prediction_max_difference_b16_vs_b8": float(
        np.abs(predictions[16] - predictions[8]).max()
    ),
    "note": "validation comparison; no equivalence claim",
}
save("results.json", result)
save("COMPLETED.json", {
    "completed": True,
    "finished_utc": datetime.now(timezone.utc).isoformat(),
})
print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
print("검증 완료:", out, flush=True)
