import gc
import json
import pickle
import time
from pathlib import Path

import lmdb
import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel

root = Path("/home/<user>/gpu-data/bio-model")
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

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

for device in ["cpu", "cuda"]:
    model = EsmModel.from_pretrained(
        root / "models/esm2-8m",
        add_pooling_layer=False
    ).eval().to(device)

    for batch_size in [1, 4, 8, 16]:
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

        # GPU에서는 입력 전송과 CPU로의 출력 회수도 측정합니다.
        def run(inputs):
            batch = {k: v.to(device) for k, v in inputs.items()}
            return model(**batch).last_hidden_state.cpu()

        timings, round_rates = [], []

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
                        raise RuntimeError("출력 크기 오류")
                    if not torch.isfinite(output).all():
                        raise RuntimeError("출력에 NaN 또는 무한대가 있습니다.")

                    round_timings.append(elapsed)

                timings.extend(round_timings)
                rate = len(sequences) / sum(round_timings)
                round_rates.append(rate)
                print(
                    f"{device}, batch {batch_size}, "
                    f"반복 {repeat + 1}/3: {rate:.2f} 서열/s",
                    flush=True
                )

        result = {
            "device": device,
            "device_name": (
                torch.cuda.get_device_name(0)
                if device == "cuda" else "CPU"
            ),
            "dtype": "float32",
            "model": "esm2-8m",
            "batch_size": batch_size,
            "input_length": 256,
            "unique_sequences": 256,
            "rounds": 3,
            "warmup_calls": 10,
            "cpu_threads": torch.get_num_threads(),
            "median_batch_ms": float(np.median(timings)) * 1000,
            "p95_batch_ms": float(np.percentile(timings, 95)) * 1000,
            "sequences_per_second": 768 / sum(timings),
            "round_sequences_per_second": round_rates,
        }
        results.append(result)

        path = root / "results/esm2-8m-cpu-gpu-batch-benchmark.json"
        path.write_text(json.dumps(results, indent=2))

    del output
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

print("\n=== CPU·GPU 배치 비교 ===")
for row in results:
    print(
        f"{row['device']:4s} | batch={row['batch_size']:2d} | "
        f"중앙값={row['median_batch_ms']:.2f} ms | "
        f"{row['sequences_per_second']:.2f} 서열/s"
    )
print("결과 저장:", path)
