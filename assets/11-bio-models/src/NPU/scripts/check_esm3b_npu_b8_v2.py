import fcntl
import hashlib
import json
import shutil
import subprocess
import time
import traceback
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import rebel
import torch
from transformers import EsmModel

ROOT = Path("/home/<user>/npu-data/bio-model")
BASE = ROOT / "results/v2/esm2-3b"
MODEL = ROOT / "models/esm2-3b"
INPUT = (
    ROOT / "results/v2/esm2-650m"
    / "incoming-gpu-20261117-052125/unpacked"
    / "results/v2/esm2-650m"
    / "gpu-check-20261117-052125-067700/common-test-32.npz"
)
REVISION = "476b639933c8baad5ad09a60ac1a87f987b656fc"

lock = (BASE / ".npu-b8-check.lock").open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("3B B8 검증이 이미 실행 중입니다.")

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

before = state()
if before.get("contexts"):
    raise SystemExit("NPU 컨텍스트가 있습니다. 다른 작업을 확인하세요.")

free_disk = shutil.disk_usage(ROOT).free / 1024**3
memory = {}
for line in Path("/proc/meminfo").read_text().splitlines():
    key, value = line.split(":", 1)
    memory[key] = int(value.strip().split()[0])
available_ram = memory["MemAvailable"] / 1024**2

print(f"디스크 여유: {free_disk:.2f} GiB", flush=True)
print(f"사용 가능 RAM: {available_ram:.2f} GiB", flush=True)
if free_disk < 18 or available_ram < 30:
    raise SystemExit(
        "이번 실행 기준인 디스크 18GiB 또는 RAM 30GiB 미만입니다. "
        "파일을 삭제하지 않고 중단합니다."
    )

source = json.loads((BASE / "model-source.json").read_text())
if not source.get("download_complete") or source["revision"] != REVISION:
    raise RuntimeError("모델 다운로드 완료 기록 또는 revision 불일치")

files = json.loads((BASE / "download-file-hashes.json").read_text())
for name, expected in files.items():
    print("모델 파일 확인:", name, flush=True)
    if sha(MODEL / name) != expected["sha256"]:
        raise RuntimeError(f"모델 파일 해시 불일치: {name}")

if sha(INPUT) != (
    "4cd03c66c3e82f62cb488049d0458a86e8ef693923eb25f35ffeb1c817782b64"
):
    raise RuntimeError("공통 입력 파일 해시 불일치")

with np.load(INPUT, allow_pickle=False) as data:
    idx = data["idx"][:4].copy()
    ids = torch.from_numpy(data["input_ids"][:4].copy())
    attention = torch.from_numpy(data["attention_mask"][:4].copy())
    mask = data["residue_mask"][:4].astype(bool)
    targets = data["targets"][:4].copy()

if tuple(ids.shape) != (4, 256) or not mask.any(axis=1).all():
    raise RuntimeError("공통 입력 크기 또는 잔기 마스크 불일치")

torch.set_num_threads(4)
stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
out = BASE / f"npu-b8-check-{stamp}"
out.mkdir(exist_ok=False)
artifact = ROOT / "compiled" / f"esm2-3b-b8-l256-{stamp}.rbln"

def save(name, value):
    (out / name).write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

save("manifest.json", {
    "model_id": source["model_id"],
    "revision": REVISION,
    "batch": 8,
    "length": 256,
    "samples": 4,
    "batch_construction": "repeat the same 4 samples twice; compare first 4 outputs",
    "indices": idx.tolist(),
    "input_file_sha256": sha(INPUT),
    "weight_files": {
        name: value for name, value in files.items()
        if name.endswith(".bin")
    },
    "script_sha256": sha(Path(__file__)),
    "torch": torch.__version__,
    "rebel_compiler": version("rebel-compiler"),
    "model_load_dtype": "float32",
    "internal_compute_precision": "unverified",
    "trace_method": "jittrace after CPU warm forward",
    "artifact": str(artifact),
    "pooling": "host float64 mean excluding padding and special tokens",
    "before_device_state": before,
    "available_ram_gib": available_ram,
    "free_disk_gib": free_disk,
})
print("결과 폴더:", out, flush=True)

try:
    class Encoder(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            return self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=False,
            )[0]

    print("1. 3B CPU FP32 모델 로드", flush=True)
    model = EsmModel.from_pretrained(
        MODEL,
        local_files_only=True,
        use_safetensors=False,
        add_pooling_layer=False,
        torch_dtype=torch.float32,
    ).eval()
    encoder = Encoder(model).eval()

    print("2. CPU 기준 계산 및 위치 계산표 생성", flush=True)
    with torch.inference_mode():
        reference = torch.cat([
            encoder(ids[i:i+1], attention[i:i+1]).cpu()
            for i in range(4)
        ]).numpy()

    if reference.shape != (4, 256, 2560):
        raise RuntimeError("CPU 출력 크기 불일치")
    if not np.isfinite(reference).all():
        raise RuntimeError("CPU 출력에 NaN/Inf가 있습니다.")

    if state().get("contexts"):
        raise RuntimeError("다른 NPU 컨텍스트가 생겨 중단합니다.")

    print("3. 3B B8 L256 컴파일 시작", flush=True)
    started = time.perf_counter()
    compiled = rebel.compile_from_torch(
        encoder,
        [
            ("input_ids", [8, 256], torch.int64),
            ("attention_mask", [8, 256], torch.int64),
        ],
        model_trace_method="jittrace",
    )
    compiled.save(str(artifact))
    compile_seconds = time.perf_counter() - started
    print("컴파일 저장:", artifact, flush=True)

    if state().get("contexts"):
        raise RuntimeError("다른 NPU 컨텍스트가 생겨 실행을 중단합니다.")

    print("4. Runtime 로드 및 서로 다른 입력 4개를 2회 실행", flush=True)
    runtime = rebel.Runtime(str(artifact), tensor_type="pt")

    def extract():
        batch_ids = ids.repeat(2, 1)
        batch_attention = attention.repeat(2, 1)
        value = runtime(batch_ids, batch_attention)
        if isinstance(value, (tuple, list)):
            value = value[0]
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value)
        value = value.detach().cpu().float().numpy().copy()
        if value.shape != (8, 256, 2560):
            raise RuntimeError(f"NPU 출력 크기 불일치: {value.shape}")
        if not np.isfinite(value).all():
            raise RuntimeError("B8 출력에 NaN/Inf가 있습니다.")
        return value[:4]

    first = extract()
    second = extract()
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise RuntimeError("NPU 출력에 NaN/Inf가 있습니다.")

    def pool(hidden):
        return (
            (hidden.astype(np.float64) * mask[..., None]).sum(axis=1)
            / mask.sum(axis=1, keepdims=True)
        )

    cpu_embedding = pool(reference)
    npu_embedding = pool(first)
    delta = (
        first[mask].astype(np.float64)
        - reference[mask].astype(np.float64)
    )
    cosine = (
        (cpu_embedding * npu_embedding).sum(axis=1)
        / (
            np.linalg.norm(cpu_embedding, axis=1)
            * np.linalg.norm(npu_embedding, axis=1)
        )
    )

    result = {
        "model": "esm2-3b",
        "batch": 8,
        "length": 256,
        "samples": 4,
    "batch_construction": "repeat the same 4 samples twice; compare first 4 outputs",
        "output_shape": list(first.shape),
        "all_finite": True,
        "repeat_bitwise_equal": bool(np.array_equal(first, second)),
        "repeat_max_absolute_difference": float(np.max(np.abs(
            first.astype(np.float64) - second.astype(np.float64)
        ))),
        "residue_hidden_mae_vs_cpu_fp32": float(np.abs(delta).mean()),
        "residue_hidden_max_error_vs_cpu_fp32": float(np.abs(delta).max()),
        "embedding_mean_cosine_vs_cpu_fp32": float(cosine.mean()),
        "embedding_min_cosine_vs_cpu_fp32": float(cosine.min()),
        "compile_and_save_seconds": compile_seconds,
        "artifact_bytes": artifact.stat().st_size,
        "artifact_sha256": sha(artifact),
        "internal_compute_precision": "unverified",
        "note": "4-sample numerical check only; no quality or energy conclusion",
    }
    np.savez_compressed(
        out / "numerics.npz",
        indices=idx, targets=targets,
        cpu_hidden=reference, npu_hidden=first,
        cpu_embeddings=cpu_embedding,
        npu_embeddings=npu_embedding,
    )
    save("summary.json", result)
    save("loaded-device-state.json", state())
    save("COMPLETED.json", {
        "completed": True,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    })
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print("3B NPU B8 수치 검증 완료:", out, flush=True)

except Exception:
    save("FAILED.json", {
        "traceback": traceback.format_exc(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    })
    raise
