import hashlib
import json
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import rebel
import torch
from transformers import AutoTokenizer, EsmModel

root = Path("/home/<user>/npu-data/bio-model")
model_dir = root / "models/esm2-150m"
out = root / "results/v1/esm2-150m"
artifact = root / "compiled/esm2-150m-b8-l256.rbln"
out.mkdir(parents=True, exist_ok=True)
artifact.parent.mkdir(parents=True, exist_ok=True)

if artifact.exists() or (out / "npu-check.json").exists():
    raise SystemExit("기존 150M 결과가 있습니다. 덮어쓰지 않습니다.")

torch.manual_seed(0)
torch.set_num_threads(4)

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

source = json.loads((out / "model-source.json").read_text())

common_path = root / "results/v1/numerics-32/common-inputs.npz"
with np.load(common_path, allow_pickle=False) as data:
    sequences = data["sequences"].tolist()
    old_ids = data["input_ids"].copy()
    old_attention = data["attention_mask"].copy()
    old_residue_mask = data["residue_mask"].copy()

tokenizer = AutoTokenizer.from_pretrained(model_dir)
tokens = tokenizer(
    sequences,
    padding="max_length",
    max_length=256,
    truncation=False,
    return_special_tokens_mask=True,
    return_tensors="pt",
)

ids = tokens["input_ids"]
attention = tokens["attention_mask"]
residue_mask = (
    attention.bool()
    & ~tokens["special_tokens_mask"].bool()
)

# 150M 토크나이저에서도 기존 공유 입력과 같은지 확인합니다.
if not np.array_equal(ids.numpy(), old_ids):
    raise RuntimeError("기존 공유 입력과 input_ids가 다릅니다.")
if not np.array_equal(attention.numpy(), old_attention):
    raise RuntimeError("기존 공유 입력과 attention_mask가 다릅니다.")
if not np.array_equal(residue_mask.numpy(), old_residue_mask):
    raise RuntimeError("기존 공유 입력과 잔기 mask가 다릅니다.")

print("공통 입력 32개 일치 확인", flush=True)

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

model = EsmModel.from_pretrained(
    model_dir, add_pooling_layer=False
).eval()
encoder = Encoder(model).eval()

print("1. CPU FP32 기준 출력 계산", flush=True)
with torch.inference_mode():
    reference = torch.cat([
        encoder(ids[i:i + 8], attention[i:i + 8])
        for i in range(0, 32, 8)
    ]).cpu().float()

if not torch.isfinite(reference).all().item():
    raise RuntimeError("CPU 출력에 비정상 값이 있습니다.")

print("2. 150M B8 L256 컴파일", flush=True)
started = time.perf_counter()
compiled = rebel.compile_from_torch(
    encoder,
    [
        ("input_ids", [8, 256], torch.int64),
        ("attention_mask", [8, 256], torch.int64),
    ],
)
compiled.save(str(artifact))
compile_seconds = time.perf_counter() - started
del compiled

def run_all(runtime):
    chunks = []
    for i in range(0, 32, 8):
        output = runtime(ids[i:i + 8], attention[i:i + 8])
        if isinstance(output, (tuple, list)):
            output = output[0]
        chunks.append(
            torch.as_tensor(output).detach().cpu().float().clone()
        )
    return torch.cat(chunks)

print("3. NPU 동일 입력 2회 실행", flush=True)
runtime = rebel.Runtime(str(artifact), tensor_type="pt")
with torch.inference_mode():
    first = run_all(runtime)
    second = run_all(runtime)

if first.shape != reference.shape:
    raise RuntimeError(
        f"출력 크기 불일치: {first.shape} / {reference.shape}"
    )
if not (
    torch.isfinite(first).all().item()
    and torch.isfinite(second).all().item()
):
    raise RuntimeError("NPU 출력에 비정상 값이 있습니다.")

mask = residue_mask.numpy()
cpu_hidden = reference.numpy()
npu_hidden = first.numpy()

def pool(hidden):
    return (
        (hidden * mask[..., None]).sum(axis=1)
        / mask.sum(axis=1, keepdims=True)
    ).astype(np.float64)

cpu_embeddings = pool(cpu_hidden)
npu_embeddings = pool(npu_hidden)

difference = np.abs(
    cpu_hidden[mask].astype(np.float64)
    - npu_hidden[mask].astype(np.float64)
)
denominator = (
    np.linalg.norm(cpu_embeddings, axis=1)
    * np.linalg.norm(npu_embeddings, axis=1)
)
cosine = (
    (cpu_embeddings * npu_embeddings).sum(axis=1)
    / np.maximum(denominator, 1e-30)
)

result = {
    "model_id": source["model_id"],
    "revision": source["revision"],
    "batch": 8,
    "input_length": 256,
    "samples": 32,
    "output_shape": list(first.shape),
    "all_finite": True,
    "repeat_bitwise_equal": bool(torch.equal(first, second)),
    "repeat_max_absolute_difference": float(
        (first - second).abs().max().item()
    ),
    "residue_hidden_mae_vs_cpu_fp32": float(difference.mean()),
    "residue_hidden_max_error_vs_cpu_fp32": float(difference.max()),
    "embedding_mean_cosine_vs_cpu_fp32": float(cosine.mean()),
    "compile_and_save_seconds": compile_seconds,
    "artifact_bytes": artifact.stat().st_size,
    "artifact_sha256": sha256(artifact),
    "model_sha256": sha256(model_dir / "model.safetensors"),
    "common_input_file_sha256": sha256(common_path),
    "script_sha256": sha256(Path(__file__)),
    "internal_compute_precision": "unverified",
    "torch": version("torch"),
    "rebel_compiler": version("rebel-compiler"),
    "finished_utc": datetime.now(timezone.utc).isoformat(),
    "note": "numerical check only; no Ridge or full-test evaluation",
}

np.savez_compressed(
    out / "cpu-npu-common32.npz",
    indices=np.arange(32),
    cpu_hidden=cpu_hidden,
    npu_hidden=npu_hidden,
    cpu_embeddings=cpu_embeddings,
    npu_embeddings=npu_embeddings,
)
(out / "npu-check.json").write_text(json.dumps(result, indent=2))

print(json.dumps(result, indent=2), flush=True)
print("결과 저장:", out, flush=True)
