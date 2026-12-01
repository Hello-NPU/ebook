import os
import pickle
from pathlib import Path

import lmdb
import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel

root = Path("/home/<user>/gpu-data/bio-model")
model_dir = root / "models/esm2-8m"
output_dir = root / "results/esm2-8m-fp32-embeddings"
output_dir.mkdir(parents=True, exist_ok=True)

batch_size = 8
chunk_size = 512

if not torch.cuda.is_available():
    raise RuntimeError("GPU가 인식되지 않습니다.")

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = EsmModel.from_pretrained(
    model_dir, add_pooling_layer=False
).eval().to("cuda")

print("사용 GPU:", torch.cuda.get_device_name(0), flush=True)

for split in ["train", "valid", "test"]:
    data_path = (
        root / "datasets/fluorescence"
        / f"fluorescence_{split}.lmdb"
    )
    env = lmdb.open(
        str(data_path), readonly=True,
        lock=False, readahead=False
    )

    with env.begin() as txn:
        count = pickle.loads(txn.get(b"num_examples"))

    split_dir = output_dir / split
    split_dir.mkdir(exist_ok=True)
    print(f"\n{split}: 총 {count}개", flush=True)

    for start in range(0, count, chunk_size):
        end = min(start + chunk_size, count)
        save_path = split_dir / f"{start:06d}-{end:06d}.npz"

        if save_path.exists():
            print(f"  {end}/{count} 저장 완료분 건너뜀", flush=True)
            continue

        with env.begin() as txn:
            items = [
                pickle.loads(txn.get(str(i).encode()))
                for i in range(start, end)
            ]

        vectors = []
        targets = []

        for offset in range(0, len(items), batch_size):
            batch = items[offset:offset + batch_size]
            sequences = [item["primary"] for item in batch]

            inputs = tokenizer(
                sequences,
                padding="max_length",
                max_length=256,
                truncation=False,
                return_special_tokens_mask=True,
                return_tensors="pt"
            )

            # 평균 계산에서 패딩과 특수 토큰을 제외합니다.
            residue_mask = (
                inputs["attention_mask"].bool()
                & ~inputs.pop("special_tokens_mask").bool()
            )

            if residue_mask.sum(dim=1).tolist() != [
                len(s) for s in sequences
            ]:
                raise RuntimeError("서열 길이와 토큰 수가 다릅니다.")

            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            residue_mask = residue_mask.to("cuda")

            with torch.inference_mode():
                hidden = model(**inputs).last_hidden_state
                embeddings = (
                    (hidden * residue_mask.unsqueeze(-1)).sum(dim=1)
                    / residue_mask.sum(dim=1, keepdim=True)
                )

            array = embeddings.cpu().numpy()
            if not np.isfinite(array).all():
                raise RuntimeError("임베딩에 NaN 또는 무한대가 있습니다.")

            vectors.append(array)
            targets.extend(
                float(item["log_fluorescence"][0])
                for item in batch
            )

        # 저장이 끝난 파일만 완료된 결과로 취급합니다.
        temporary = save_path.with_suffix(".tmp")
        with temporary.open("wb") as f:
            np.savez_compressed(
                f,
                embeddings=np.concatenate(vectors),
                targets=np.asarray(targets, dtype=np.float32),
                indices=np.arange(start, end)
            )
        os.replace(temporary, save_path)

        print(f"  {end}/{count} 저장 완료", flush=True)

    env.close()

print("\n전체 임베딩 추출 완료", flush=True)
print("저장 위치:", output_dir, flush=True)
