import fcntl
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from transformers import AutoConfig, AutoTokenizer

ROOT = Path("/home/<user>/gpu-data/bio-model")
BASE = ROOT / "results/v2/esm2-3b"
MODEL_ID = "facebook/esm2_t36_3B_UR50D"
DESTINATION = ROOT / "models/esm2-3b"
STAGING = ROOT / "models/esm2-3b.download"
SOURCE = BASE / "model-source.json"

lock = (BASE / ".download.lock").open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("3B 다운로드가 이미 실행 중입니다.")

if DESTINATION.exists():
    raise SystemExit(
        f"모델 폴더가 이미 있습니다. 덮어쓰지 않습니다: {DESTINATION}"
    )

free = shutil.disk_usage(ROOT).free / 1024**3
print(f"남은 디스크: {free:.2f} GiB", flush=True)
if free < 35:
    raise SystemExit(
        "다운로드·후속 실험 준비용 여유 공간 35GiB 미만입니다."
    )

def save_source(value):
    temporary = SOURCE.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(SOURCE)

if SOURCE.exists():
    record = json.loads(SOURCE.read_text())
    if record["model_id"] != MODEL_ID:
        raise SystemExit("기록된 모델 ID 불일치")
    revision = record["revision"]
else:
    revision = HfApi().model_info(MODEL_ID).sha
    if not revision:
        raise RuntimeError("모델 revision 확인 실패")
    record = {
        "model_id": MODEL_ID,
        "revision": revision,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "download_complete": False,
        "evaluation_started": False,
    }
    save_source(record)

print("모델:", MODEL_ID, flush=True)
print("고정 revision:", revision, flush=True)

snapshot_download(
    repo_id=MODEL_ID,
    revision=revision,
    local_dir=str(STAGING),
    allow_patterns=[
        "config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
        "*.safetensors",
        "*.safetensors.index.json",
        "pytorch_model*.bin",
        "pytorch_model.bin.index.json",
        "README.md",
    ],
)

weights = sorted(STAGING.glob("*.safetensors")) + sorted(STAGING.glob("pytorch_model*.bin"))
if not weights:
    raise RuntimeError("가중치 파일이 없습니다.")

# 분할 가중치라면 인덱스에 명시된 파일도 모두 확인합니다.
for index in list(STAGING.glob("*.safetensors.index.json")) + list(STAGING.glob("pytorch_model.bin.index.json")):
    content = json.loads(index.read_text())
    for name in set(content["weight_map"].values()):
        if not (STAGING / name).is_file():
            raise RuntimeError(f"분할 가중치 누락: {name}")

config = AutoConfig.from_pretrained(STAGING, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(
    STAGING, local_files_only=True
)
if config.hidden_size != 2560 or config.num_hidden_layers != 36:
    raise RuntimeError("예상과 다른 3B 모델 설정입니다.")

manifest = {}
for path in sorted(STAGING.iterdir()):
    if not path.is_file():
        continue
    print("파일 검증:", path.name, flush=True)
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    manifest[path.name] = {
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }

(BASE / "download-file-hashes.json").write_text(
    json.dumps(manifest, indent=2), encoding="utf-8"
)
STAGING.rename(DESTINATION)

record.update({
    "download_complete": True,
    "download_finished_at_utc": datetime.now(timezone.utc).isoformat(),
    "local_model_dir": str(DESTINATION),
    "hidden_size": config.hidden_size,
    "layers": config.num_hidden_layers,
    "downloaded_file_bytes": sum(v["bytes"] for v in manifest.values()),
    "tokenizer_class": type(tokenizer).__name__,
})
save_source(record)
print(json.dumps(record, indent=2, ensure_ascii=False), flush=True)
print("3B 다운로드·파일 검증 완료", flush=True)
print("아직 모델 추론·NPU 컴파일은 실행하지 않았습니다.", flush=True)
