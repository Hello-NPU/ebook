import json
from pathlib import Path

import rebel
import torch
from transformers import AutoTokenizer, EsmModel

root = Path("/home/<user>/npu-data/bio-model")
model_dir = root / "models/esm2-8m"
artifact = root / "compiled/esm2-8m-b16-l256.rbln"

class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=False
        )[0]

tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = EsmModel.from_pretrained(
    model_dir, add_pooling_layer=False
).eval()
encoder = Encoder(model).eval()

inputs = tokenizer(
    ["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"] * 16,
    padding="max_length",
    max_length=256,
    truncation=False,
    return_tensors="pt"
)
ids = inputs["input_ids"]
mask = inputs["attention_mask"]

print("1. CPU 기준 출력 계산", flush=True)
with torch.inference_mode():
    reference = encoder(ids, mask)

print("2. ATOM용 컴파일 시작", flush=True)
compiled = rebel.compile_from_torch(
    encoder,
    [
        ("input_ids", [16, 256], torch.int64),
        ("attention_mask", [16, 256], torch.int64),
    ],
)
compiled.save(str(artifact))
print("컴파일 저장:", artifact, flush=True)

print("3. NPU 실행", flush=True)
runtime = rebel.Runtime(str(artifact), tensor_type="pt")
output = runtime(ids, mask)

if isinstance(output, (tuple, list)):
    output = output[0]

if not isinstance(output, torch.Tensor):
    output = torch.as_tensor(output)

output = output.cpu()
if output.shape != reference.shape:
    raise RuntimeError(
        f"출력 크기 불일치: {output.shape} / {reference.shape}"
    )

# 비교에서는 패딩 위치를 제외합니다.
active = mask.bool()
difference = (reference[active] - output[active]).abs()

result = {
    "output_shape": list(output.shape),
    "all_finite": bool(torch.isfinite(output).all()),
    "nonpadding_mean_absolute_difference": difference.mean().item(),
    "nonpadding_max_absolute_difference": difference.max().item(),
}

path = root / "results/esm2-8m-npu-b16-check.json"
path.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2), flush=True)
print("NPU 실행 완료", flush=True)
