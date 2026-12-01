import gc
import json
import pickle
import time
from pathlib import Path

import lmdb
import numpy as np
import rebel
import torch
from transformers import AutoTokenizer

root = Path("/home/<user>/npu-data/bio-model")
torch.set_num_threads(4)

env = lmdb.open(
    str(root / "datasets/fluorescence/fluorescence_train.lmdb"),
    readonly=True, lock=False, readahead=False
)
with env.begin() as txn:
    sequences = [
        pickle.loads(txn.get(str(i).encode()))["primary"]
        for i in range(256)
    ]
env.close()

tokenizer = AutoTokenizer.from_pretrained(root / "models/esm2-8m")
results = []

for batch_size in [1, 4, 8, 16]:
    # 모든 배치 크기에서 동일한 서열 256개를 사용합니다.
    batches = [
        tokenizer(
            sequences[i:i + batch_size],
            padding="max_length",
            max_length=256,
            truncation=False,
            return_tensors="pt"
        )
        for i in range(0, len(sequences), batch_size)
    ]

    runtime = rebel.Runtime(
        str(root / f"compiled/esm2-8m-b{batch_size}-l256.rbln"),
        tensor_type="pt"
    )

    def run(inputs):
        output = runtime(
            inputs["input_ids"], inputs["attention_mask"]
        )
        if isinstance(output, (tuple, list)):
            output = output[0]
        return torch.as_tensor(output).cpu()

    timings = []
    round_rates = []

    with torch.inference_mode():
        for i in range(10):
            run(batches[i % len(batches)])

        for repeat in range(3):
            round_timings = []

            for inputs in batches:
                start = time.perf_counter()
                output = run(inputs)
                elapsed = time.perf_counter() - start

                if tuple(output.shape) != (batch_size, 256, 320):
                    raise RuntimeError(f"출력 크기 오류: {output.shape}")
                if not torch.isfinite(output).all():
                    raise RuntimeError("출력에 NaN 또는 무한대가 있습니다.")

                round_timings.append(elapsed)

            timings.extend(round_timings)
            rate = len(sequences) / sum(round_timings)
            round_rates.append(rate)

            print(
                f"batch {batch_size}, 반복 {repeat + 1}/3: "
                f"{rate:.2f} 서열/s",
                flush=True
            )

    result = {
        "device": "RBLN-CA22",
        "model": "esm2-8m",
        "batch_size": batch_size,
        "input_length": 256,
        "unique_sequences": len(sequences),
        "rounds": 3,
        "warmup_calls": 10,
        "cpu_threads": torch.get_num_threads(),
        "internal_compute_dtype": "not verified",
        "median_batch_ms": float(np.median(timings)) * 1000,
        "p95_batch_ms": float(np.percentile(timings, 95)) * 1000,
        "sequences_per_second": (
            len(sequences) * 3 / sum(timings)
        ),
        "round_sequences_per_second": round_rates,
        "timing_scope": (
            "runtime call including host input and output; "
            "excluding tokenization, pooling, prediction and validation"
        ),
    }
    results.append(result)

    # 각 조건이 끝날 때 중간 결과도 저장합니다.
    path = root / "results/esm2-8m-npu-batch-benchmark.json"
    path.write_text(json.dumps(results, indent=2))

    del output
    del runtime
    gc.collect()

print("\n=== NPU 배치 비교 ===")
for row in results:
    print(
        f"batch={row['batch_size']:2d} | "
        f"중앙값={row['median_batch_ms']:.2f} ms | "
        f"p95={row['p95_batch_ms']:.2f} ms | "
        f"{row['sequences_per_second']:.2f} 서열/s"
    )

print("결과 저장:", path)
