import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from transformers import EsmModel

ROOT = Path("/home/<user>/gpu-data/bio-model")
BASE = ROOT / "results/v2/esm2-3b"
MODEL = ROOT / "models/esm2-3b"
REFERENCE = ROOT / "results/v2/esm2-650m/gpu-check-20261117-052125-067700"
UUID = "GPU-a5c04cd3-82f8-6f08-8237-6ca59159191f"

processes = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
     "--format=csv,noheader,nounits"], text=True,
)
for line in processes.splitlines():
    fields = [x.strip() for x in line.split(",")]
    if len(fields) == 2 and fields[0] == UUID:
        if int(fields[1]) != os.getpid():
            raise SystemExit(f"他 GPU 작업 확인 필요: PID {fields[1]}".replace("他", "다른"))

if not torch.cuda.is_available():
    raise SystemExit("GPU 사용 불가")
actual_uuid = str(torch.cuda.get_device_properties(0).uuid)
if actual_uuid.removeprefix("GPU-") != UUID.removeprefix("GPU-"):
    raise SystemExit("예상과 다른 GPU입니다.")

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

source = json.loads((BASE / "model-source.json").read_text())
if (
    not source.get("download_complete")
    or source["revision"] != "476b639933c8baad5ad09a60ac1a87f987b656fc"
):
    raise RuntimeError("다운로드 완료 기록 또는 revision 불일치")

files = json.loads((BASE / "download-file-hashes.json").read_text())
for name, expected in files.items():
    print("파일 확인:", name, flush=True)
    if sha(MODEL / name) != expected["sha256"]:
        raise RuntimeError(f"파일 해시 불일치: {name}")

input_path = REFERENCE / "common-train-256.npz"
expected_input = json.loads((REFERENCE / "summary.json").read_text())
if sha(input_path) != expected_input["train_input_file_sha256"]:
    raise RuntimeError("공통 입력 해시 불일치")

with np.load(input_path, allow_pickle=False) as data:
    ids = torch.from_numpy(data["input_ids"][:8].copy())
    attention = torch.from_numpy(data["attention_mask"][:8].copy())
    mask = data["residue_mask"][:8].astype(bool)

stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
out = BASE / f"gpu-fp16-check-{stamp}"
out.mkdir(exist_ok=False)

def save(name, value):
    (out / name).write_text(json.dumps(value, indent=2))

save("manifest.json", {
    "model": "esm2-3b",
    "revision": source["revision"],
    "precision": "fp16",
    "autocast": False,
    "gpu_uuid": UUID,
    "torch": torch.__version__,
    "script_sha256": sha(Path(__file__)),
    "model_file_hashes": files,
    "input_file_sha256": sha(input_path),
    "data": "fluorescence train indices 0..7",
    "length": 256,
})
print("결과 폴더:", out, flush=True)
print("3B를 GPU FP16으로 직접 로드", flush=True)

model = EsmModel.from_pretrained(
    MODEL, local_files_only=True,
    use_safetensors=False,
    add_pooling_layer=False,
    torch_dtype=torch.float16,
).eval().to("cuda")

embeddings = {}
results = []
with torch.inference_mode():
    for batch in (1, 8):
        print(f"B{batch}: 같은 입력 8개를 2회 실행", flush=True)
        torch.cuda.reset_peak_memory_stats()

        def extract():
            parts = []
            for start in range(0, 8, batch):
                value = model(
                    input_ids=ids[start:start+batch].to("cuda"),
                    attention_mask=attention[start:start+batch].to("cuda"),
                ).last_hidden_state.float().cpu()
                parts.append(value.numpy().copy())
            return np.concatenate(parts)

        first = extract()
        second = extract()
        if first.shape != (8, 256, 2560):
            raise RuntimeError("출력 크기 불일치")
        if not np.isfinite(first).all() or not np.isfinite(second).all():
            raise RuntimeError("출력에 NaN/Inf가 있습니다.")

        embedding = (
            (first * mask[..., None]).sum(axis=1)
            / mask.sum(axis=1, keepdims=True)
        ).astype(np.float64)
        embeddings[batch] = embedding
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        row = {
            "batch": batch,
            "samples": 8,
            "all_finite": True,
            "repeat_bitwise_equal": bool(np.array_equal(first, second)),
            "repeat_max_difference": float(np.abs(first-second).max()),
            "torch_peak_allocated_gib": (
                torch.cuda.max_memory_allocated() / 1024**3
            ),
            "torch_peak_reserved_gib": (
                torch.cuda.max_memory_reserved() / 1024**3
            ),
            "device_free_gib": free_bytes / 1024**3,
            "device_total_gib": total_bytes / 1024**3,
        }
        results.append(row)
        np.savez_compressed(
            out / f"gpu-fp16-b{batch}.npz",
            indices=np.arange(8), hidden=first, embeddings=embedding,
        )
        print(json.dumps(row, indent=2), flush=True)

cosine = (
    (embeddings[1] * embeddings[8]).sum(axis=1)
    / (
        np.linalg.norm(embeddings[1], axis=1)
        * np.linalg.norm(embeddings[8], axis=1)
    )
)
summary = {
    "runs": results,
    "embedding_mean_cosine_b1_vs_b8": float(cosine.mean()),
    "embedding_mae_b1_vs_b8": float(
        np.abs(embeddings[1]-embeddings[8]).mean()
    ),
    "note": "GPU FP16 execution check; no FP32 fidelity or downstream quality evaluation",
}
save("summary.json", summary)
save("COMPLETED.json", {"completed": True})
print(json.dumps(summary, indent=2), flush=True)
print("3B GPU FP16 검증 완료:", out, flush=True)
