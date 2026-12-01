import hashlib
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rebel
import torch

root = Path("/home/<user>/npu-data/bio-model")
out = root / "results/v1/numerics-32"
summary_path = out / "npu-summary.json"

if summary_path.exists():
    raise SystemExit("이미 NPU 비교 결과가 있습니다. 덮어쓰지 않습니다.")

torch.set_num_threads(4)
started = datetime.now(timezone.utc).isoformat()

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

input_path = out / "common-inputs.npz"
manifest = json.loads((out / "manifest.json").read_text())

if sha256(input_path) != manifest["input_sha256"]:
    raise RuntimeError("공통 입력 파일의 해시가 GPU 기록과 다릅니다.")

with np.load(input_path, allow_pickle=False) as data:
    ids = data["input_ids"].copy()
    attention = data["attention_mask"].copy()
    mask = data["residue_mask"].astype(bool)

with np.load(out / "cpu-fp32-b8.npz", allow_pickle=False) as data:
    cpu_hidden = data["hidden"].copy()
    cpu_embeddings = data["embeddings"].copy()
    cpu_predictions = data["predictions"].copy()

with (root / "results/esm2-8m-ridge.pkl").open("rb") as f:
    predictor = pickle.load(f)

if ids.shape != (32, 256):
    raise RuntimeError(f"예상과 다른 입력 크기: {ids.shape}")

def execute(runtime, batch):
    chunks = []
    for start in range(0, len(ids), batch):
        x = torch.from_numpy(ids[start:start + batch].copy())
        a = torch.from_numpy(attention[start:start + batch].copy())
        result = runtime(x, a)

        if isinstance(result, (tuple, list)):
            result = result[0]

        if isinstance(result, torch.Tensor):
            result = result.detach().cpu().float().numpy()
        else:
            result = np.asarray(result, dtype=np.float32)

        expected = (batch, 256, 320)
        if result.shape != expected:
            raise RuntimeError(
                f"예상 출력 {expected}, 실제 출력 {result.shape}"
            )
        chunks.append(result.copy())

    return np.concatenate(chunks, axis=0)

def pool(hidden):
    # GPU 비교와 동일하게 호스트에서 평균 풀링합니다.
    return (
        (hidden * mask[..., None]).sum(axis=1)
        / mask.sum(axis=1, keepdims=True)
    ).astype(np.float64)

rows = []

for batch in (1, 8):
    artifact = root / f"compiled/esm2-8m-b{batch}-l256.rbln"
    if not artifact.is_file():
        raise FileNotFoundError(artifact)

    print(f"NPU batch {batch}: 기존 산출물 로드", flush=True)
    runtime = rebel.Runtime(str(artifact), tensor_type="pt")

    first = execute(runtime, batch)
    second = execute(runtime, batch)

    if not (
        np.isfinite(first).all()
        and np.isfinite(second).all()
    ):
        raise RuntimeError("NPU 출력에 비정상 값이 있습니다.")

    embeddings = pool(first)
    predictions = predictor.predict(embeddings)

    difference = np.abs(
        first[mask].astype(np.float64)
        - cpu_hidden[mask].astype(np.float64)
    )
    denominator = (
        np.linalg.norm(embeddings, axis=1)
        * np.linalg.norm(cpu_embeddings, axis=1)
    )
    cosine = (
        (embeddings * cpu_embeddings).sum(axis=1)
        / np.maximum(denominator, 1e-30)
    )

    row = {
        "device": "npu",
        "internal_compute_precision": "unverified",
        "batch": batch,
        "samples": len(ids),
        "input_length": 256,
        "artifact_sha256": sha256(artifact),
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
            np.abs(predictions - cpu_predictions).mean()
        ),
    }

    # 同じbatchのGPU出力と比較します。
    for precision in ("fp32", "fp16", "bf16"):
        reference_path = out / f"gpu-{precision}-b{batch}.npz"
        if not reference_path.exists():
            continue

        with np.load(reference_path, allow_pickle=False) as data:
            gpu_hidden = data["hidden"]
            gpu_predictions = data["predictions"]

            row[f"residue_hidden_mae_vs_gpu_{precision}"] = float(
                np.abs(
                    first[mask].astype(np.float64)
                    - gpu_hidden[mask].astype(np.float64)
                ).mean()
            )
            row[f"prediction_mae_vs_gpu_{precision}"] = float(
                np.abs(predictions - gpu_predictions).mean()
            )

    np.savez_compressed(
        out / f"npu-b{batch}.npz",
        hidden=first,
        embeddings=embeddings,
        predictions=predictions,
    )
    rows.append(row)
    print(json.dumps(row, indent=2), flush=True)
    del runtime

summary_path.write_text(json.dumps(rows, indent=2))

run = {
    "started_utc": started,
    "finished_utc": datetime.now(timezone.utc).isoformat(),
    "input_sha256": sha256(input_path),
    "script_sha256": sha256(Path(__file__)),
    "repeat_scope": "two executions using the same loaded artifact",
    "internal_compute_precision": "unverified",
}
(out / "npu-run-manifest.json").write_text(
    json.dumps(run, indent=2)
)

print("완료:", summary_path, flush=True)
