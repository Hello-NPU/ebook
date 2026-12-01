import fcntl
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

ROOT = Path("/home/<user>/npu-data/bio-model")
BASE = ROOT / "results/v2/esm2-3b"
MODEL_ID = "facebook/esm2_t36_3B_UR50D"
REVISION = "476b639933c8baad5ad09a60ac1a87f987b656fc"
STAGING = ROOT / "models/esm2-3b.download"
DESTINATION = ROOT / "models/esm2-3b"
SOURCE = BASE / "model-source.json"

lock = (BASE / ".download.lock").open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("3B 다운로드가 이미 실행 중입니다.")

if DESTINATION.exists():
    raise SystemExit(f"모델 폴더가 이미 있습니다: {DESTINATION}")

free = shutil.disk_usage(ROOT).free / 1024**3
print(f"남은 디스크: {free:.2f} GiB", flush=True)
if free < 30:
    raise SystemExit(
        "다운로드·컴파일 준비용 여유 공간이 30GiB 미만입니다. "
        "파일을 삭제하지 않고 중단합니다."
    )

if SOURCE.exists():
    record = json.loads(SOURCE.read_text())
    if (
        record["model_id"] != MODEL_ID
        or record["revision"] != REVISION
    ):
        raise SystemExit("기존 모델 기록과 다릅니다.")
else:
    record = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "download_complete": False,
        "evaluation_started": False,
    }
    SOURCE.write_text(json.dumps(record, indent=2))

print("모델:", MODEL_ID, flush=True)
print("고정 revision:", REVISION, flush=True)
print("NPU 연산은 아직 실행하지 않습니다.", flush=True)

snapshot_download(
    repo_id=MODEL_ID,
    revision=REVISION,
    local_dir=str(STAGING),
    allow_patterns=[
        "config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
        "pytorch_model*.bin",
        "pytorch_model.bin.index.json",
        "README.md",
    ],
    max_workers=2,
)

index_path = STAGING / "pytorch_model.bin.index.json"
index = json.loads(index_path.read_text())
weight_names = sorted(set(index["weight_map"].values()))
for name in weight_names:
    if not (STAGING / name).is_file():
        raise RuntimeError(f"분할 가중치 누락: {name}")

config = AutoConfig.from_pretrained(STAGING, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(
    STAGING, local_files_only=True
)
if config.hidden_size != 2560 or config.num_hidden_layers != 36:
    raise RuntimeError("예상과 다른 3B 모델 설정")

manifest = {}
for path in sorted(STAGING.iterdir()):
    if not path.is_file():
        continue
    print("파일 해시 계산:", path.name, flush=True)
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    manifest[path.name] = {
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }

(BASE / "download-file-hashes.json").write_text(
    json.dumps(manifest, indent=2)
)
STAGING.rename(DESTINATION)

record.update({
    "download_complete": True,
    "download_finished_at_utc": datetime.now(timezone.utc).isoformat(),
    "local_model_dir": str(DESTINATION),
    "layers": config.num_hidden_layers,
    "hidden_size": config.hidden_size,
    "weight_files": weight_names,
    "downloaded_file_bytes": sum(v["bytes"] for v in manifest.values()),
})
SOURCE.write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2), flush=True)
print("NPU 서버 3B 다운로드 완료", flush=True)
