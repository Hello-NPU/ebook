import fcntl
import hashlib
import json
import os
import pickle
import subprocess
import traceback
from datetime import datetime, timezone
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
BASE = ROOT / "results/v2/esm2-3b"
MODEL = ROOT / "models/esm2-3b"
UUID = "GPU-a5c04cd3-82f8-6f08-8237-6ca59159191f"
REVISION = "476b639933c8baad5ad09a60ac1a87f987b656fc"
BATCH, LENGTH = 8, 256
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]

if Path.cwd() != ROOT:
    raise SystemExit("GPU 프로젝트 폴더에서 실행하세요.")

lock = (BASE / ".gpu-full.lock").open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("3B 전체 평가가 이미 실행 중입니다.")

processes = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
     "--format=csv,noheader,nounits"], text=True,
)
for line in processes.splitlines():
    fields = [x.strip() for x in line.split(",")]
    if len(fields) == 2 and fields[0] == UUID:
        if int(fields[1]) != os.getpid():
            raise SystemExit(f"다른 GPU 계산 작업이 있습니다: PID {fields[1]}")

if not torch.cuda.is_available():
    raise SystemExit("GPU 사용 불가")
actual = str(torch.cuda.get_device_properties(0).uuid)
if actual.removeprefix("GPU-") != UUID.removeprefix("GPU-"):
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

source = json.loads((BASE / "model-source.json").read_text())
if not source.get("download_complete") or source["revision"] != REVISION:
    raise RuntimeError("모델 다운로드 기록 또는 revision 불일치")
model_files = json.loads((BASE / "download-file-hashes.json").read_text())
for name, expected in model_files.items():
    if sha(MODEL / name) != expected["sha256"]:
        raise RuntimeError(f"모델 파일 해시 불일치: {name}")

stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
out = BASE / f"gpu-full-{stamp}"
out.mkdir(exist_ok=False)

def save(name, value):
    path = out / name
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)

dataset_hashes = {
    split: sha(
        ROOT / "datasets/fluorescence"
        / f"fluorescence_{split}.lmdb/data.mdb"
    )
    for split in ("train", "valid", "test")
}
save("manifest.json", {
    "model_id": source["model_id"],
    "revision": REVISION,
    "gpu_uuid": UUID,
    "torch": torch.__version__,
    "batch": BATCH,
    "length": LENGTH,
    "model_file_hashes": model_files,
    "dataset_sha256": dataset_hashes,
    "script_sha256": sha(Path(__file__)),
    "alphas": ALPHAS,
    "alpha_selection": "highest valid Spearman; first alpha wins ties",
    "training": "FP32 train features only; no train+valid refit",
    "pooling": "host FP32 masked sum / integer residue count; then float64",
    "last_batch": "repeat final sequence to B8; discard extras",
    "precision": "explicit model dtype; no autocast; TF32 disabled",
})
print("結果 폴더:".replace("結果", "결과"), out, flush=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

def read_split(split):
    env = lmdb.open(
        str(ROOT / "datasets/fluorescence" / f"fluorescence_{split}.lmdb"),
        readonly=True, lock=False, readahead=False,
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
    expected = {"train": 21446, "valid": 5362, "test": 27217}[split]
    if count != expected:
        raise RuntimeError(f"{split} 개수 불일치: {count}")
    return items

def extract(split, precision):
    items = read_split(split)
    targets = np.asarray(
        [float(item["log_fluorescence"][0]) for item in items],
        dtype=np.float64,
    )
    features = []
    digest = hashlib.sha256()
    with torch.inference_mode():
        for start in range(0, len(items), BATCH):
            stop = min(start + BATCH, len(items))
            valid_count = stop - start
            sequences = [item["primary"] for item in items[start:stop]]
            sequences += [sequences[-1]] * (BATCH - valid_count)
            inputs = tokenizer(
                sequences, padding="max_length", max_length=LENGTH,
                truncation=False, return_special_tokens_mask=True,
                return_tensors="pt",
            )
            ids = inputs["input_ids"]
            attention = inputs["attention_mask"]
            mask = (
                attention.bool()
                & ~inputs["special_tokens_mask"].bool()
            ).numpy()
            if tuple(ids.shape) != (BATCH, LENGTH):
                raise RuntimeError("입력 크기 불일치")
            if not mask.any(axis=1).all():
                raise RuntimeError("빈 잔기 마스크")
            for array in (ids.numpy(), attention.numpy(), mask):
                digest.update(array[:valid_count].tobytes())

            hidden = model(
                input_ids=ids.to("cuda"),
                attention_mask=attention.to("cuda"),
            ).last_hidden_state.float().cpu().numpy()
            if not np.isfinite(hidden).all():
                raise RuntimeError("hidden에 NaN/Inf가 있습니다.")
            embedding = (
                (hidden * mask[..., None]).sum(axis=1)
                / mask.sum(axis=1, keepdims=True)
            ).astype(np.float64)
            features.append(embedding[:valid_count])

            if stop % 512 == 0 or stop == len(items):
                print(f"{precision} {split}: {stop}/{len(items)}", flush=True)

    x = np.concatenate(features)
    if x.shape != (len(items), 2560) or not np.isfinite(x).all():
        raise RuntimeError("최종 특징 크기 또는 유한값 확인 필요")
    if not np.isfinite(targets).all():
        raise RuntimeError("정답에 NaN/Inf가 있습니다.")
    np.savez_compressed(
        out / f"gpu-{precision}-{split}-features.npz",
        indices=np.arange(len(items)), targets=targets, embeddings=x,
    )
    save(f"{precision}-{split}-input-audit.json", {
        "sha256": digest.hexdigest(),
        "layout": "per batch: valid input_ids, attention_mask, residue_mask",
    })
    return x, targets

def metrics(y, pred):
    if not np.isfinite(pred).all():
        raise RuntimeError("예측에 NaN/Inf가 있습니다.")
    error = pred - y
    return {
        "samples": len(y),
        "spearman": float(spearmanr(y, pred).statistic),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
    }

try:
    print("1. 3B GPU FP32 모델 로드", flush=True)
    model = EsmModel.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=False,
        add_pooling_layer=False, torch_dtype=torch.float32,
    ).eval().to("cuda")

    print("2. FP32 train·valid 특징 추출", flush=True)
    train_x, train_y = extract("train", "fp32")
    valid_x, valid_y = extract("valid", "fp32")

    print("3. 검증 데이터로 Ridge alpha 선택", flush=True)
    selection, best_score, predictor = [], -np.inf, None
    for alpha in ALPHAS:
        candidate = make_pipeline(
            StandardScaler(), Ridge(alpha=alpha, solver="svd")
        )
        candidate.fit(train_x, train_y)
        score = float(spearmanr(
            valid_y, candidate.predict(valid_x)
        ).statistic)
        if not np.isfinite(score):
            raise RuntimeError("검증 Spearman이 유한하지 않습니다.")
        selection.append({"alpha": alpha, "valid_spearman": score})
        print(f"alpha={alpha}: valid Spearman={score:.6f}", flush=True)
        if score > best_score:
            best_score = score
            predictor = candidate
            best_alpha = alpha

    save("selection.json", {
        "selected_alpha": best_alpha,
        "valid_spearman": best_score,
        "candidates": selection,
    })
    with (out / "ridge.pkl").open("wb") as f:
        pickle.dump(predictor, f)
    predictor_hash = sha(out / "ridge.pkl")
    del train_x, valid_x

    results = {}
    for precision, dtype in (
        ("fp32", torch.float32),
        ("fp16", torch.float16),
    ):
        print(f"4. {precision} 전체 test 평가", flush=True)
        model.to(dtype=dtype)
        x, y = extract("test", precision)
        pred = predictor.predict(x)
        results[precision] = {
            **metrics(y, pred),
            "predictor_sha256": predictor_hash,
        }
        np.savez_compressed(
            out / f"gpu-{precision}-b8-predictions.npz",
            indices=np.arange(len(y)), targets=y, predictions=pred,
        )
        save("metrics.json", results)
        del x

    results["mean_target_baseline"] = metrics(
        y, np.full_like(y, train_y.mean())
    )
    # 定数予測では相関を定義できないため、誤差だけを記録します。
    results["mean_target_baseline"].pop("spearman")
    save("metrics.json", results)
    save("COMPLETED.json", {
        "completed": True,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    })
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)
    print("3B GPU 전체 평가 완료:", out, flush=True)

except Exception:
    save("FAILED.json", {
        "traceback": traceback.format_exc(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    })
    raise
