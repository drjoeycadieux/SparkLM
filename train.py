import argparse
import os
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken

parser = argparse.ArgumentParser()
parser.add_argument("--smoke-test", action="store_true", help="Run a tiny CPU training test")
args = parser.parse_args()

# --- Hyperparameters (~30M parameters) ---
DATA_DIR = "data_fineweb_edu"
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 4       # Effective batch = 64 sequences (32,768 tokens/step)
BLOCK_SIZE = 512           # Context length
GPT2_VOCAB_SIZE = 50257
VOCAB_SIZE = 50304         # Padded from GPT-2 vocabulary size to multiple of 64
EMBED_DIM = 384
NUM_HEADS = 6
NUM_LAYERS = 6
MAX_LR = 6e-4
MIN_LR = 6e-5
WARMUP_STEPS = 100
MAX_STEPS = 1500
EVAL_INTERVAL = 150
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = (
    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
) if DEVICE == "cuda" else torch.float32
EVAL_ITERS = 20
CHECKPOINT_PATH = "fineweb_edu_llm.pt"

if args.smoke_test:
    BATCH_SIZE = 1
    GRAD_ACCUM_STEPS = 1
    BLOCK_SIZE = 64
    EMBED_DIM = 96
    NUM_HEADS = 4
    NUM_LAYERS = 2
    WARMUP_STEPS = 1
    MAX_STEPS = 2
    EVAL_INTERVAL = 1
    EVAL_ITERS = 2
    CHECKPOINT_PATH = "fineweb_edu_llm_smoke.pt"

# --- 1. Memory-Mapped Data Loader ---
train_data = np.memmap(os.path.join(DATA_DIR, "train.bin"), dtype=np.uint16, mode="r")
val_data = np.memmap(os.path.join(DATA_DIR, "val.bin"), dtype=np.uint16, mode="r")

def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - BLOCK_SIZE - 1, (BATCH_SIZE,))
    x = torch.stack([torch.from_numpy((data[i : i + BLOCK_SIZE]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i + 1 : i + 1 + BLOCK_SIZE]).astype(np.int64)) for i in ix])
    return x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)

# --- 2. RoPE + SwiGLU + RMSNorm Architecture ---
def precompute_freqs_cis(dim, max_seq_len, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)

def apply_rotary_emb(xq, xk, freqs_cis):
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(2)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)

class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x, freqs_cis):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.num_heads, self.head_dim)
        k = k.view(B, T, self.num_heads, self.head_dim)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_emb(q, k, freqs_cis[:T])
        q, k = q.transpose(1, 2), k.transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))

class SwiGLU(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        hidden = int(8 / 3 * embed_dim)
        self.w1 = nn.Linear(embed_dim, hidden, bias=False)
        self.w2 = nn.Linear(embed_dim, hidden, bias=False)
        self.w3 = nn.Linear(hidden, embed_dim, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))

class Block(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.norm1 = nn.RMSNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, num_heads)
        self.norm2 = nn.RMSNorm(embed_dim)
        self.mlp = SwiGLU(embed_dim)

    def forward(self, x, freqs_cis):
        x = x + self.attn(self.norm1(x), freqs_cis)
        x = x + self.mlp(self.norm2(x))
        return x

class ModernLLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB_SIZE, EMBED_DIM)
        self.blocks = nn.ModuleList([Block(EMBED_DIM, NUM_HEADS) for _ in range(NUM_LAYERS)])
        self.norm_f = nn.RMSNorm(EMBED_DIM)
        self.lm_head = nn.Linear(EMBED_DIM, VOCAB_SIZE, bias=False)
        self.tok_emb.weight = self.lm_head.weight  # Weight tying

        freqs_cis = precompute_freqs_cis(EMBED_DIM // NUM_HEADS, BLOCK_SIZE)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    def forward(self, idx, targets=None):
        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x, self.freqs_cis)
        logits = self.lm_head(self.norm_f(x))
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), targets.view(-1)) if targets is not None else None
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=60, temperature=0.8, top_k=40):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -BLOCK_SIZE:])
            logits = logits[:, -1, :] / temperature
            logits[:, GPT2_VOCAB_SIZE:] = -float("Inf")
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("Inf")
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx

# --- 3. Cosine LR Schedule & Evaluation ---
def get_lr(step):
    if step < WARMUP_STEPS:
        return MAX_LR * (step + 1) / WARMUP_STEPS
    decay_ratio = (step - WARMUP_STEPS) / (MAX_STEPS - WARMUP_STEPS)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return MIN_LR + coeff * (MAX_LR - MIN_LR)

@torch.no_grad()
def estimate_loss(model):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = get_batch(split)
            with torch.amp.autocast(device_type=DEVICE, dtype=DTYPE, enabled=DEVICE == "cuda"):
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

# --- 4. Training Loop ---
model = ModernLLM().to(DEVICE)
print(f"Initialized ModernLLM: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params on {DEVICE}")

optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, betas=(0.9, 0.95), weight_decay=0.1)
scaler = torch.amp.GradScaler(enabled=(DTYPE == torch.float16))

for step in range(MAX_STEPS):
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    if step % EVAL_INTERVAL == 0 or step == MAX_STEPS - 1:
        losses = estimate_loss(model)
        print(f"Step {step:4d} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} | LR: {lr:.2e}")

    optimizer.zero_grad(set_to_none=True)
    for _ in range(GRAD_ACCUM_STEPS):
        x, y = get_batch("train")
        with torch.amp.autocast(device_type=DEVICE, dtype=DTYPE, enabled=DEVICE == "cuda"):
            _, loss = model(x, y)
            loss = loss / GRAD_ACCUM_STEPS
        scaler.scale(loss).backward()

    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

torch.save(model.state_dict(), CHECKPOINT_PATH)
print(f"Saved checkpoint to '{CHECKPOINT_PATH}'")

# --- 5. Sample Generation ---
enc = tiktoken.get_encoding("gpt2")
model.eval()
prompt = torch.tensor([enc.encode("Photosynthesis is the process by which")], device=DEVICE)
out = model.generate(prompt, max_new_tokens=8 if args.smoke_test else 60)
print("\n--- Generated Sample ---")
print(enc.decode(out[0].tolist()))