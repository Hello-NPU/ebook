import os
import argparse
import json
import pickle
import subprocess
import threading
import time
from pathlib import Path

import lmdb
import numpy as np
import torch
from transformers import AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("device", choices=["gpu", "npu"])
parser.add_argument("--gpu-id", default="1")
args = parser.parse_args()

repeat_id = os.environ["ENERGY_REPEAT"]
root = Path(__file__).resolve().parent.parent
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def read_power():
    if args.device == "gpu":
        text = subprocess.check_output(
            [
                "nvidia-smi", "-i", args.gpu_id,
                "--query-gpu=power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True, timeout=10
        )
        return float(text.strip())

    data = json.loads(subprocess.check_output(
        ["rbln-stat", "-j"], text=True, timeout=10
    ))
    device = next(d for d in data["devices"] if d["npu"] == 0)
    value = device["card_power"]
    if not value.endswith("uW"):
        raise RuntimeError(f"예상과 다른 전력 단위: {value}")
    return float(value[:-2]) / 1_000_000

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
output_dir = root / "results"
output_dir.mkdir(exist_ok=True)

for batch_size in [8]:
    batches = [
        tokenizer(
            sequences[i:i + batch_size],
            padding="max_length",
            max_length=256,
            truncation=False,
            return_tensors="pt"
        )
        for i in range(0, 256, batch_size)
    ]

    if args.device == "gpu":
        from transformers import EsmModel
        model = EsmModel.from_pretrained(
            root / "models/esm2-8m",
            add_pooling_layer=False
        ).eval().to("cuda")

        def run(batch):
            inputs = {k: v.to("cuda") for k, v in batch.items()}
            return model(**inputs).last_hidden_state.cpu()
    else:
        import rebel
        runtime = rebel.Runtime(
            str(root / f"compiled/esm2-8m-b{batch_size}-l256.rbln"),
            tensor_type="pt"
        )

        def run(batch):
            output = runtime(
                batch["input_ids"], batch["attention_mask"]
            )
            if isinstance(output, (tuple, list)):
                output = output[0]
            return torch.as_tensor(output).cpu()

    print(f"\nbatch {batch_size}: 준비 실행 5초", flush=True)
    index = 0
    with torch.inference_mode():
        warmup_start = time.perf_counter()
        while time.perf_counter() - warmup_start < 5:
            run(batches[index % len(batches)])
            index += 1

        samples = []
        errors = []
        stop = threading.Event()

        def monitor():
            while not stop.is_set():
                try:
                    before = time.perf_counter()
                    watts = read_power()
                    after = time.perf_counter()
                    samples.append({
                        "time": (before + after) / 2,
                        "watts": watts
                    })
                except Exception as exc:
                    errors.append(str(exc))
                stop.wait(1.0)

        thread = threading.Thread(target=monitor)
        thread.start()

        print(f"batch {batch_size}: 추론·전력 측정 60초", flush=True)
        calls = 0
        start = time.perf_counter()
        try:
            while time.perf_counter() - start < 60:
                run(batches[index % len(batches)])
                index += 1
                calls += 1
            end = time.perf_counter()
        finally:
            stop.set()
            thread.join()

    trace = {
        "device": args.device,
        "batch_size": batch_size,
        "start": start,
        "end": end,
        "samples": samples,
        "errors": errors,
    }
    trace_path = output_dir / (
        f"esm2-8m-{args.device}-repeat-{repeat_id}-b{batch_size}-power-trace.json"
    )
    trace_path.write_text(json.dumps(trace, indent=2))

    watts = [
        s["watts"] for s in samples
        if start <= s["time"] <= end
    ]
    if errors or len(watts) < 10:
        raise RuntimeError(
            f"전력 측정 확인 필요: 샘플 {len(watts)}개, 오류 {errors}"
        )

    elapsed = end - start
    processed = calls * batch_size
    mean_power = float(np.mean(watts))

    result = {
        "device": args.device,
        "batch_size": batch_size,
        "input_length": 256,
        "elapsed_seconds": elapsed,
        "processed_sequences": processed,
        "sequences_per_second": processed / elapsed,
        "mean_card_power_w": mean_power,
        "estimated_card_energy_j": mean_power * elapsed,
        "estimated_j_per_sequence": mean_power * elapsed / processed,
        "power_samples": len(watts),
        "energy_method": "mean sampled card power times elapsed",
        "idle_power_subtracted": False,
    }
    results.append(result)
    (output_dir / f"esm2-8m-{args.device}-repeat-{repeat_id}-energy.json").write_text(
        json.dumps(results, indent=2)
    )
    print(json.dumps(result, indent=2), flush=True)

    if args.device == "gpu":
        del model
        torch.cuda.empty_cache()
    else:
        del runtime

print("\n=== 에너지 비교 ===")
for row in results:
    print(
        f"batch={row['batch_size']:2d} | "
        f"{row['sequences_per_second']:.2f} 서열/s | "
        f"{row['mean_card_power_w']:.2f} W | "
        f"{row['estimated_j_per_sequence'] * 1000:.2f} mJ/서열"
    )
