import fcntl
import hashlib
import json
import socket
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
BASE = ROOT / "results/v2/esm2-650m"
UNPACKED = BASE / "incoming-gpu-20261117-052125/unpacked"
MODEL = UNPACKED / "models/esm2-650m"
CHECK = (
    UNPACKED / "results/v2/esm2-650m"
    / "gpu-check-20261117-052125-067700"
)

lock = (BASE / ".npu-check.lock").open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("650M NPU 검증이 이미 실행 중입니다.")

def device_state():
    return json.loads(subprocess.check_output(
        ["rbln-stat", "-j"], text=True, timeout=15
    ))

before = device_state()
if before.get("contexts"):
    raise SystemExit("NPU 실행 컨텍스트가 있습니다. 사용 상태를 확인하세요.")

torch.set_num_threads(4)

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

expected = json.loads((CHECK / "summary.json").read_text())
model_hash = sha(MODEL / "model.safetensors")
input_hash = sha(CHECK / "common-test-32.npz")

if model_hash != expected["model_sha256"]:
    raise RuntimeError("모델 해시 불일치")
if input_hash != expected["test_input_file_sha256"]:
    raise RuntimeError("공통 입력 해시 불일치")

with np.load(CHECK / "common-test-32.npz", allow_pickle=False) as data:
    idx = data["idx"].copy()
    ids = torch.from_numpy(data["input_ids"].copy())
    attention = torch.from_numpy(data["attention_mask"].copy())
    mask = data["residue_mask"].astype(bool)
    targets = data["targets"].copy()

with np.load(CHECK / "gpu-fp32-b8.npz", allow_pickle=False) as data:
    if not np.array_equal(idx, data["idx"]):
        raise RuntimeError("GPU 기준 샘플 순서 불일치")
    if not np.array_equal(targets, data["targets"]):
        raise RuntimeError("GPU 기준 정답 불일치")
    reference_hidden = data["hidden"].copy()
    reference_embeddings = data["embeddings"].copy()

if tuple(ids.shape) != (32, 256):
    raise RuntimeError(f"입력 크기 불일치: {ids.shape}")
if reference_hidden.shape != (32, 256, 1280):
    raise RuntimeError("GPU 기준 출력 크기 불일치")

stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
out = BASE / f"npu-check-{stamp}"
out.mkdir(exist_ok=False)
artifact = ROOT / "compiled" / f"esm2-650m-b8-l256-{stamp}.rbln"

def save(name, value):
    (out / name).write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

save("manifest.json", {
    "model": "esm2-650m",
    "revision": "08e4846e537177426273712802403f7ba8261b6c",
    "host": socket.gethostname(),
    "batch": 8,
    "length": 256,
    "samples": 32,
    "model_sha256": model_hash,
    "input_file_sha256": input_hash,
    "gpu_reference_sha256": sha(CHECK / "gpu-fp32-b8.npz"),
    "script_sha256": sha(Path(__file__)),
    "torch": torch.__version__,
    "rebel_compiler": version("rebel-compiler"),
    "internal_compute_precision": "unverified",
    "comparison": "GPU FP32 reference; not CPU reference",
    "pooling": "host float64 mean excluding padding and special tokens",
    "artifact": str(artifact),
    "before_device_state": before,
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

    print("1. 650M 모델을 CPU FP32로 로드", flush=True)
    model = EsmModel.from_pretrained(
        MODEL, local_files_only=True, add_pooling_layer=False,
    ).eval().to(dtype=torch.float32)
    encoder = Encoder(model).eval()

    print("고정 길이 256의 위치 계산표를 CPU에서 미리 생성", flush=True)
    with torch.inference_mode():
        warm_output = encoder(ids[:8], attention[:8])
    if tuple(warm_output.shape) != (8, 256, 1280):
        raise RuntimeError("CPU 준비 출력 크기 불일치")
    if not torch.isfinite(warm_output).all().item():
        raise RuntimeError("CPU 준비 출력에 NaN/Inf가 있습니다.")
    del warm_output

    save("compile-workaround.json", {
        "method": "CPU warm forward before explicit jittrace",
        "fixed_input_shape": [8, 256],
        "purpose": "populate rotary position tables before tracing",
        "source_script_sha256": sha(
            ROOT / "scripts/check_esm650m_npu_v2.py"
        ),
        "weights_changed": False,
    })

    # 모델을 불러오는 동안 다른 사용자가 시작했는지 다시 확인합니다.
    if device_state().get("contexts"):
        raise RuntimeError("다른 NPU 컨텍스트가 생겨 컴파일을 중단합니다.")

    print("2. NPU B8 L256 컴파일 시작", flush=True)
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

    if device_state().get("contexts"):
        raise RuntimeError("다른 NPU 컨텍스트가 생겨 실행을 중단합니다.")

    print("3. Runtime 로드 및 공통 32개 입력 2회 실행", flush=True)
    runtime = rebel.Runtime(str(artifact), tensor_type="pt")

    def extract():
        parts = []
        for start in range(0, 32, 8):
            value = runtime(
                ids[start:start + 8],
                attention[start:start + 8],
            )
            if isinstance(value, (tuple, list)):
                value = value[0]
            if not isinstance(value, torch.Tensor):
                value = torch.as_tensor(value)
            value = value.detach().cpu()
            if tuple(value.shape) != (8, 256, 1280):
                raise RuntimeError(f"NPU 출력 크기 불일치: {value.shape}")
            parts.append(value.numpy().copy())
        return np.concatenate(parts)

    first = extract()
    second = extract()
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise RuntimeError("NPU 출력에 NaN/Inf가 있습니다.")

    embeddings = (
        (first.astype(np.float64) * mask[..., None]).sum(axis=1)
        / mask.sum(axis=1, keepdims=True)
    )
    delta = (
        first[mask].astype(np.float64)
        - reference_hidden[mask].astype(np.float64)
    )
    cosine = (
        (embeddings * reference_embeddings).sum(axis=1)
        / (
            np.linalg.norm(embeddings, axis=1)
            * np.linalg.norm(reference_embeddings, axis=1)
        )
    )

    result = {
        "model": "esm2-650m",
        "batch": 8,
        "length": 256,
        "samples": 32,
        "output_shape": list(first.shape),
        "output_dtype": str(first.dtype),
        "all_finite": True,
        "repeat_bitwise_equal": bool(np.array_equal(first, second)),
        "repeat_max_absolute_difference": float(np.max(np.abs(
            first.astype(np.float64) - second.astype(np.float64)
        ))),
        "residue_hidden_mae_vs_gpu_fp32": float(np.abs(delta).mean()),
        "residue_hidden_max_error_vs_gpu_fp32": float(np.abs(delta).max()),
        "embedding_mean_cosine_vs_gpu_fp32": float(cosine.mean()),
        "embedding_min_cosine_vs_gpu_fp32": float(cosine.min()),
        "compile_and_save_seconds": compile_seconds,
        "artifact_bytes": artifact.stat().st_size,
        "artifact_sha256": sha(artifact),
        "internal_compute_precision": "unverified",
        "note": "numerical check only; no full-test quality or energy conclusion",
    }
    np.savez_compressed(
        out / "npu-b8.npz",
        idx=idx, targets=targets,
        hidden=first, embeddings=embeddings,
    )
    save("summary.json", result)
    save("loaded-device-state.json", device_state())
    save("COMPLETED.json", {
        "completed": True,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    })
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print("650M NPU 수치 검증 완료:", out, flush=True)

except Exception:
    save("FAILED.json", {
        "traceback": traceback.format_exc(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    })
    raise
