import os
import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

# Target ~20 million tokens (~40 MB on disk) for fast single-GPU experimentation
TARGET_TOKENS = 20_000_000
VAL_RATIO = 0.05
OUT_DIR = "data_fineweb_edu"
os.makedirs(OUT_DIR, exist_ok=True)

enc = tiktoken.get_encoding("gpt2")
eot = enc.eot_token

print("Streaming FineWeb-Edu (sample-10BT)...")
dataset = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    streaming=True,
)

all_tokens = []
pbar = tqdm(total=TARGET_TOKENS, unit="tok")

for row in dataset:
    toks = enc.encode_ordinary(row["text"])
    toks.append(eot)
    all_tokens.extend(toks)
    pbar.update(len(toks))
    if len(all_tokens) >= TARGET_TOKENS:
        break

pbar.close()

# Convert to uint16 (fits GPT-2 vocab size of 50,257) and split train/val
tokens_np = np.array(all_tokens[:TARGET_TOKENS], dtype=np.uint16)
split_idx = int(len(tokens_np) * (1 - VAL_RATIO))

tokens_np[:split_idx].tofile(os.path.join(OUT_DIR, "train.bin"))
tokens_np[split_idx:].tofile(os.path.join(OUT_DIR, "val.bin"))
print(f"Saved {split_idx:,} train tokens and {len(tokens_np) - split_idx:,} val tokens to '{OUT_DIR}/'.")