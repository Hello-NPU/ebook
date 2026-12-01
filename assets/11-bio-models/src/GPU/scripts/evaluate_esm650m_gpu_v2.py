import fcntl
import hashlib
import json
import os
import pickle
import socket
import subprocess
import traceback
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import lmdb
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, EsmModel

ROOT = Path("/home/<user>/gpu-data/bio-model")
BASE = ROOT / "results/v2/esm2-650m"
MODEL_DIR = ROOT / "models/esm2-650m"
BATCH = 8
LENGTH = 256
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]

BASE.mkdir(parents=True, exist_ok=True)

# 같은 작업의 중복 실행을 방지합니다.
lock = (BASE / ".gpu-full.lock").open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("650M 전체 평가가 이미 실행 중입니다.")

stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
OUT = BASE / f"gpu-full-{stamp}"
OUT.mkdir(exist_ok=False)

def now():
    return datetime.now(timezone.utc).isoformat()

def save_json(name, value):
    path = OUT / name
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def read_split(split):
    path = ROOT / "datasets/fluorescence" / f"fluorescence_{split}.lmdb"
    env = lmdb.open(
        str(path), readonly=True, lock=False, readahead=False
    )
    try:
        with env.begin() as txn:
            count = pickle.loads(txn.get(b"num_examples"))
            items = [
                pickle.loads(txn.get(str(i).encode()))
                for i in range(count)
            ]
    finally:
        env.close()

    return items, sha(path / "data.mdb")

def metrics(targets, predictions):
    error = predictions - targets
    result = {
        "spearman": float(spearmanr(targets, predictions).statistic),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "samples": len(targets),
    }
    if not all(np.isfinite(result[k]) for k in ["spearman", "mae", "rmse"]):
        raise RuntimeError("품질 지표에 비정상 값이 있습니다.")
    return result

def main():
    print("실행 폴더:", OUT, flush=True)

    if not torch.cuda.is_available():
        raise RuntimeError("GPU 사용 불가")

    source = json.loads((BASE / "model-source.json").read_text())
    download = json.loads(
        (BASE / "download-file-hashes.json").read_text()
    )

    model_hash = sha(MODEL_DIR / "model.safetensors")
    if model_hash != download["model.safetensors"]["sha256"]:
        raise RuntimeError("다운로드 기록과 모델 해시가 다릅니다.")

    torch.manual_seed(20261117)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    properties = torch.cuda.get_device_properties(0)
    plan = {
        "run_id": OUT.name,
        "protocol_version": "v2-full-quality-host-fp32sum-fp64divide",
        "started_utc": now(),
        "model_source": source,
        "model_sha256": model_hash,
        "script_sha256": sha(Path(__file__)),
        "host": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_uuid": str(getattr(properties, "uuid", "unknown")),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "versions": {
            name: version(name) for name in [
                "torch", "transformers", "numpy",
                "scipy", "scikit-learn", "lmdb",
            ]
        },
        "batch": BATCH,
        "length": LENGTH,
        "pooling": (
            "FP32 hidden on host; residue sum in FP32; "
            "divide by int64 residue count; float64 embedding; "
            "matches previous 150M full-evaluation expression"
        ),
        "numerics_check_difference": (
            "earlier 650M 32-sample check pooled in float64; "
            "this full-quality protocol preserves previous full-evaluation pooling"
        ),
        "alphas": ALPHAS,
        "selection": "highest valid Spearman; exact ties choose smaller alpha",
        "fit": "train only; no train+valid refit",
        "test_precisions": ["fp32", "fp16"],
        "precision_mode": "explicit dtype; no autocast; TF32 disabled",
        "last_batch": "repeat final sequence to B8; discard added outputs",
        "scope": "quality evaluation; not a controlled speed or energy benchmark",
        "dataset_sha256": {},
    }
    save_json("plan.json", plan)
    (OUT / "packages.txt").write_text(
        subprocess.check_output(
            [os.sys.executable, "-m", "pip", "freeze"], text=True
        ),
        encoding="utf-8",
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR, local_files_only=True
    )

    def extract(model, split, precision):
        items, data_hash = read_split(split)
        plan["dataset_sha256"][split] = data_hash
        count = len(items)
        targets = np.asarray([
            float(item["log_fluorescence"][0]) for item in items
        ], dtype=np.float64)

        sequence_digest = hashlib.sha256()
        for i, item in enumerate(items):
            sequence_digest.update(str(i).encode())
            sequence_digest.update(b"\0")
            sequence_digest.update(item["primary"].encode())
            sequence_digest.update(b"\n")

        vectors = []
        with torch.inference_mode():
            for start in range(0, count, BATCH):
                batch_items = items[start:start+BATCH]
                valid_count = len(batch_items)
                sequences = [item["primary"] for item in batch_items]

                if valid_count < BATCH:
                    sequences += [sequences[-1]] * (BATCH-valid_count)

                inputs = tokenizer(
                    sequences,
                    padding="max_length",
                    max_length=LENGTH,
                    truncation=False,
                    return_special_tokens_mask=True,
                    return_tensors="pt",
                )

                if tuple(inputs["input_ids"].shape) != (BATCH, LENGTH):
                    raise RuntimeError("입력 크기가 B8·L256과 다릅니다.")

                residue_mask = (
                    inputs["attention_mask"].bool()
                    & ~inputs.pop("special_tokens_mask").bool()
                ).numpy()

                counts = residue_mask.sum(axis=1, keepdims=True)
                if (counts == 0).any():
                    raise RuntimeError("아미노산 위치가 없는 입력입니다.")

                gpu_inputs = {
                    key: value.to("cuda") for key, value in inputs.items()
                }
                hidden = model(**gpu_inputs).last_hidden_state
                hidden = hidden.float().cpu().numpy()

                if not np.isfinite(hidden).all():
                    raise RuntimeError(
                        f"{precision}/{split}/{start}: 비정상 hidden"
                    )

                # 기존 150M 전체 평가 코드와 같은 합산·나눗셈 방식입니다.
                embedding = (
                    (hidden * residue_mask[..., None]).sum(axis=1)
                    / counts
                ).astype(np.float64)

                if not np.isfinite(embedding).all():
                    raise RuntimeError("비정상 임베딩")

                vectors.append(embedding[:valid_count])

                done = min(start+BATCH, count)
                if done % 512 == 0 or done == count:
                    print(
                        f"{precision} {split}: {done}/{count}",
                        flush=True,
                    )

        features = np.concatenate(vectors)
        np.savez_compressed(
            OUT / f"gpu-{precision}-{split}-features.npz",
            indices=np.arange(count, dtype=np.int64),
            targets=targets,
            embeddings=features,
        )
        save_json(
            f"gpu-{precision}-{split}-data.json",
            {
                "samples": count,
                "data_mdb_sha256": data_hash,
                "ordered_sequence_sha256": sequence_digest.hexdigest(),
            },
        )
        return features, targets

    print("1. 650M FP32 모델 로드", flush=True)
    model = EsmModel.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        add_pooling_layer=False,
    ).eval().to(device="cuda", dtype=torch.float32)

    if model.config.hidden_size != 1280:
        raise RuntimeError("650M 특징 차원이 아닙니다.")

    print("2. train·valid 특징 추출", flush=True)
    x_train, y_train = extract(model, "train", "fp32")
    x_valid, y_valid = extract(model, "valid", "fp32")

    print("3. valid로 Ridge alpha 선택", flush=True)
    best = None
    best_score = -float("inf")
    best_alpha = None
    choices = []

    for alpha in ALPHAS:
        predictor = make_pipeline(
            StandardScaler(),
            Ridge(alpha=alpha, solver="svd"),
        )
        predictor.fit(x_train, y_train)
        score = float(
            spearmanr(y_valid, predictor.predict(x_valid)).statistic
        )
        if not np.isfinite(score):
            raise RuntimeError("valid Spearman 비정상")

        choices.append({"alpha": alpha, "valid_spearman": score})
        print(
            f"alpha={alpha:g}: valid Spearman={score:.8f}",
            flush=True,
        )

        if score > best_score:
            best = predictor
            best_score = score
            best_alpha = alpha

    with (OUT / "ridge.pkl").open("wb") as f:
        pickle.dump(best, f)

    save_json("selection.json", {
        "choices": choices,
        "selected_alpha": best_alpha,
        "selected_valid_spearman": best_score,
    })

    print("예측기 고정. 선택 alpha:", best_alpha, flush=True)
    del x_train, x_valid

    results = {}
    reference_targets = None

    for precision in ["fp32", "fp16"]:
        if precision == "fp16":
            model = model.to(dtype=torch.float16)

        print(f"4. 전체 test 평가: {precision}", flush=True)
        x_test, y_test = extract(model, "test", precision)

        if reference_targets is None:
            reference_targets = y_test.copy()
        elif not np.array_equal(reference_targets, y_test):
            raise RuntimeError("정밀도 간 target 순서 불일치")

        predictions = best.predict(x_test)
        if not np.isfinite(predictions).all():
            raise RuntimeError("비정상 예측")

        result = metrics(y_test, predictions)
        result["predictor_sha256"] = sha(OUT / "ridge.pkl")
        results[precision] = result

        np.savez_compressed(
            OUT / f"gpu-{precision}-b8-predictions.npz",
            indices=np.arange(len(y_test), dtype=np.int64),
            targets=y_test,
            predictions=predictions,
        )
        save_json("metrics.json", results)
        print(precision, json.dumps(result, indent=2), flush=True)
        del x_test

    results["mean_target_baseline"] = {
        "mae": float(np.abs(reference_targets-y_train.mean()).mean()),
        "rmse": float(np.sqrt(
            np.mean((reference_targets-y_train.mean())**2)
        )),
    }
    save_json("metrics.json", results)

    plan["predictor_sha256"] = sha(OUT / "ridge.pkl")
    plan["selected_alpha"] = best_alpha
    plan["finished_utc"] = now()
    save_json("manifest.json", plan)

    checksums = {}
    for path in sorted(OUT.iterdir()):
        if path.is_file():
            checksums[path.name] = sha(path)
    save_json("file-hashes.json", checksums)
    save_json("COMPLETED.json", {
        "completed": True,
        "finished_utc": now(),
    })

    print("\n=== 650M GPU 全体評価 완료 ===".replace(
        "全体評価", "전체 평가"
    ), flush=True)
    print(json.dumps(results, indent=2), flush=True)
    print("결과 폴더:", OUT, flush=True)

try:
    main()
except Exception:
    save_json("FAILED.json", {
        "failed_utc": now(),
        "traceback": traceback.format_exc(),
    })
    raise
