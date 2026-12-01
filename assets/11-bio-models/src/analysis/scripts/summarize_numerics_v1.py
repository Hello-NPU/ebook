import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

root = Path("/home/<user>/npu-data/bio-model/results/v1/numerics-32")
output = root / "comparison-summary.json"

with np.load(root / "common-inputs.npz", allow_pickle=False) as data:
    targets = data["targets"].astype(np.float64)
    mask = data["residue_mask"].astype(bool)

names = [
    "cpu-fp32-b8",
    "gpu-fp32-b1",
    "gpu-fp32-b8",
    "gpu-fp16-b1",
    "gpu-fp16-b8",
    "gpu-bf16-b1",
    "gpu-bf16-b8",
    "npu-b1",
    "npu-b8",
]

runs = {}
quality = {}

for name in names:
    with np.load(root / f"{name}.npz", allow_pickle=False) as data:
        runs[name] = {
            "hidden": data["hidden"].astype(np.float64),
            "predictions": data["predictions"].astype(np.float64),
        }

    predictions = runs[name]["predictions"]
    errors = predictions - targets
    quality[name] = {
        "samples": len(targets),
        "spearman": float(spearmanr(targets, predictions).statistic),
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
    }

batch_comparison = {}

for prefix in ("gpu-fp32", "gpu-fp16", "gpu-bf16", "npu"):
    first = runs[f"{prefix}-b1"]
    eighth = runs[f"{prefix}-b8"]

    hidden_error = np.abs(
        first["hidden"][mask] - eighth["hidden"][mask]
    )
    prediction_error = np.abs(
        first["predictions"] - eighth["predictions"]
    )

    batch_comparison[prefix] = {
        "residue_hidden_mae_b1_vs_b8": float(hidden_error.mean()),
        "residue_hidden_max_error_b1_vs_b8": float(hidden_error.max()),
        "prediction_mae_b1_vs_b8": float(prediction_error.mean()),
        "prediction_max_error_b1_vs_b8": float(prediction_error.max()),
    }

result = {
    "scope": "exploratory; first 32 test samples; not full-test evaluation",
    "quality_vs_ground_truth": quality,
    "batch1_vs_batch8": batch_comparison,
}

output.write_text(json.dumps(result, indent=2))

print("=== 같은 설정에서 batch 1과 8의 차이 ===")
for name, row in batch_comparison.items():
    print(
        f"{name:10s} | "
        f"hidden MAE={row['residue_hidden_mae_b1_vs_b8']:.8f} | "
        f"예측 MAE={row['prediction_mae_b1_vs_b8']:.6f}"
    )

print("\n=== 정답 대비 소표본 성능: 탐색용 ===")
for name, row in quality.items():
    print(
        f"{name:13s} | "
        f"Spearman={row['spearman']:.6f} | "
        f"MAE={row['mae']:.6f} | "
        f"RMSE={row['rmse']:.6f}"
    )

print("\n결과 저장:", output)
