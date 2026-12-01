"""교육용 최소 예제. 과거 서버 원본이 아닌, 성공 코드의 흐름을 정리한 새 예제.
모델/토큰 입력이 로컬에 준비되어 있어야 합니다. 기본: B8 L256.
실제 NPU 재실행 검증은 하지 않았습니다. SDK 0.10.1 기준 API입니다.
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import rebel
import torch
from transformers import EsmModel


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


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def state():
    return json.loads(subprocess.check_output(['rbln-stat', '-j'], text=True))


def ensure_available():
    info = state()
    if info.get('contexts'):
        raise RuntimeError('NPU 사용 컨텍스트가 있습니다. 공유 장치 사용 일정을 확인하세요.')
    return info


def as_tensor(value):
    if isinstance(value, (tuple, list)):
        value = value[0]
    return torch.as_tensor(value).detach().cpu().float()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True,
                        help='input_ids, attention_mask를 담은 NPZ. dtype=int64')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--length', type=int, default=256)
    args = parser.parse_args()
    if args.batch < 1 or args.length < 1:
        parser.error('배치와 길이는 양수여야 합니다.')
    if args.output_dir.exists():
        parser.error('출력 폴더가 이미 있습니다. 새 경로를 사용하세요.')
    before = ensure_available()
    with np.load(args.inputs, allow_pickle=False) as data:
        ids_np = data['input_ids'][:args.batch].copy()
        mask_np = data['attention_mask'][:args.batch].copy()
    expected = (args.batch, args.length)
    if ids_np.shape != expected or mask_np.shape != expected:
        raise ValueError(f'입력은 {expected}여야 합니다.')
    if ids_np.dtype != np.int64 or mask_np.dtype != np.int64:
        raise ValueError('두 입력 모두 int64여야 합니다.')
    ids = torch.from_numpy(ids_np)
    mask = torch.from_numpy(mask_np)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    model = EsmModel.from_pretrained(
        args.model_dir, local_files_only=True, add_pooling_layer=False,
    ).eval().to(dtype=torch.float32)
    encoder = Encoder(model).eval()
    # CPU 기준 출력과 고정 길이 rotary cache 준비. 반복 NPU 추론의 CPU 대체가 아님.
    with torch.inference_mode():
        reference = encoder(ids, mask).detach().cpu().float()
    if not torch.isfinite(reference).all():
        raise RuntimeError('CPU 기준 출력 NaN/Inf')
    ensure_available()
    compiled = rebel.compile_from_torch(
        encoder,
        [('input_ids', list(expected), torch.int64),
         ('attention_mask', list(expected), torch.int64)],
        model_trace_method='jittrace',
    )
    artifact = args.output_dir / 'model.rbln'
    compiled.save(str(artifact))
    ensure_available()
    runtime = rebel.Runtime(str(artifact), tensor_type='pt')
    first = as_tensor(runtime(ids, mask))
    second = as_tensor(runtime(ids, mask))
    if first.shape != reference.shape or second.shape != reference.shape:
        raise RuntimeError('출력 shape 불일치')
    if not torch.isfinite(first).all() or not torch.isfinite(second).all():
        raise RuntimeError('NPU 출력 NaN/Inf')
    active = mask.bool()
    difference = (first[active] - reference[active]).abs()
    result = {
        'educational_example': True,
        'finished_utc': datetime.now(timezone.utc).isoformat(),
        'model_dir': str(args.model_dir.resolve()),
        'input_file_sha256': sha(args.inputs),
        'script_sha256': sha(__file__),
        'artifact_sha256': sha(artifact),
        'versions': {p: version(p) for p in
                     ['torch', 'transformers', 'rebel-compiler']},
        'input_shape': list(expected),
        'output_shape': list(first.shape),
        'repeat_bitwise_equal': torch.equal(first, second),
        'nonpadding_hidden_mae_vs_cpu': difference.mean().item(),
        'nonpadding_hidden_max_error_vs_cpu': difference.max().item(),
        'mask_note': 'attention mask: includes special tokens; not residue-only comparison',
        'internal_compute_precision': 'unverified',
        'device_before': before,
        'note': 'Execution check only. No equivalence, task-quality, speed, or energy conclusion.',
    }
    (args.output_dir / 'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
