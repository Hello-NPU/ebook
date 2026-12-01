import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root = Path("/home/<user>/gpu-data/bio-model")
data_dir = root / "results/esm2-8m-fp32-embeddings"

expected_counts = {
    "train": 21446,
    "valid": 5362,
    "test": 27217,
}

def load_split(split):
    files = sorted((data_dir / split).glob("*.npz"))
    if not files:
        raise RuntimeError(f"{split}: 저장 파일이 없습니다.")

    vectors, targets, indices = [], [], []
    for path in files:
        with np.load(path) as data:
            vectors.append(data["embeddings"])
            targets.append(data["targets"])
            indices.append(data["indices"])

    x = np.concatenate(vectors).astype(np.float64)
    y = np.concatenate(targets).astype(np.float64)
    ids = np.concatenate(indices)

    if not np.array_equal(ids, np.arange(expected_counts[split])):
        raise RuntimeError(f"{split}: 데이터가 누락되거나 중복됐습니다.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise RuntimeError(f"{split}: NaN 또는 무한대가 있습니다.")

    print(f"{split}: 특징 {x.shape}, 정답 {y.shape}", flush=True)
    return x, y

def metrics(y, prediction):
    return {
        "spearman": float(spearmanr(y, prediction).statistic),
        "mae": float(np.mean(np.abs(y - prediction))),
        "rmse": float(np.sqrt(np.mean((y - prediction) ** 2))),
    }

x_train, y_train = load_split("train")
x_valid, y_valid = load_split("valid")
x_test, y_test = load_split("test")

best_model = None
best_alpha = None
best_score = -np.inf
validation_results = []

# 설정 선택에는 검증 데이터만 사용합니다.
for alpha in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="svd"))
    model.fit(x_train, y_train)

    score = metrics(y_valid, model.predict(x_valid))
    validation_results.append({"alpha": alpha, **score})
    print(
        f"alpha={alpha:g}: "
        f"검증 Spearman={score['spearman']:.4f}",
        flush=True
    )

    if np.isfinite(score["spearman"]) and score["spearman"] > best_score:
        best_score = score["spearman"]
        best_model = model
        best_alpha = alpha

if best_model is None:
    raise RuntimeError("유효한 예측기를 선택하지 못했습니다.")

test_prediction = best_model.predict(x_test)

# 단순 기준: 모든 단백질에 학습 데이터의 평균 형광값을 예측합니다.
baseline = np.full(y_test.shape, y_train.mean(), dtype=np.float64)

result = {
    "model": "esm2-8m",
    "embedding_device": "GPU",
    "embedding_dtype": "float32",
    "predictor": "StandardScaler + Ridge",
    "selected_alpha": best_alpha,
    "validation_results": validation_results,
    "test": metrics(y_test, test_prediction),
    "mean_baseline_test": {
        "mae": float(np.mean(np.abs(y_test - baseline))),
        "rmse": float(np.sqrt(np.mean((y_test - baseline) ** 2))),
    },
}

result_path = root / "results/esm2-8m-fluorescence-metrics.json"
result_path.write_text(json.dumps(result, indent=2))

with (root / "results/esm2-8m-ridge.pkl").open("wb") as f:
    pickle.dump(best_model, f)

np.savez_compressed(
    root / "results/esm2-8m-test-predictions.npz",
    targets=y_test,
    predictions=test_prediction
)

print("\n선택된 alpha:", best_alpha)
print("시험 데이터 결과:")
print(json.dumps(result["test"], indent=2))
print("평균값만 예측한 기준:")
print(json.dumps(result["mean_baseline_test"], indent=2))
print("결과 저장:", result_path)
