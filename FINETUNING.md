# Fine-tuning an open instruct model

The from-scratch experiment in `train.py` is separate from this workflow. This
path uses the open-weight `Qwen/Qwen2.5-1.5B-Instruct` model as a capable
starting point and trains a small LoRA adapter on your examples. The base model
is downloaded when the tokenizer/model is first loaded; review its license and
terms before using or redistributing it.

## Prepare a GPU environment

Use a CUDA GPU runtime with about 16 GB of VRAM recommended for the defaults.
This workspace has no detected GPU, so use a GPU notebook or cloud machine.
Install a PyTorch build compatible with that environment's CUDA runtime, then
install the remaining dependencies:

```bash
python -m pip install -r requirements-finetune.txt
```

Upload or clone this project into the GPU environment. Keep private or
confidential examples off third-party services unless you have permission to
send them there.

## Prepare examples

Each JSONL line must be one object with a `messages` array. Use `system`,
`user`, and `assistant` roles with string `content`. See
`data/instructions.example.jsonl` for the expected shape. It is only a format
demo, not enough data to meaningfully improve a model. Create a larger,
high-quality training set and a separate held-out validation file, for example
`data/instructions.jsonl` and `data/validation.jsonl`.

Check the data and tokenizer before starting training:

```bash
python finetune.py \
  --train-file data/instructions.jsonl \
  --validation-file data/validation.jsonl \
  --dry-run
```

Then train the adapter:

```bash
python finetune.py \
  --train-file data/instructions.jsonl \
  --validation-file data/validation.jsonl \
  --output-dir outputs/sparklm-lora
```

The output directory contains a LoRA adapter and tokenizer, not a standalone
copy of the base model. Keep the same base model ID when loading the adapter.
The model will only learn the behavior represented in the examples; measure it
on held-out Q&A, coding, and tool-request examples before relying on it.

## Test the adapter

On the GPU machine, start an interactive session:

```bash
python chat_finetuned.py --adapter-dir outputs/sparklm-lora
```

Or send one prompt:

```bash
python chat_finetuned.py \
  --adapter-dir outputs/sparklm-lora \
  --prompt "In Python, how do I remove duplicates while preserving order?"
```

The chat script displays tool-request JSON as text only. It does not execute
tools.

## Tool requests

The example dataset teaches the model to emit JSON requests for only two
illustrative tools: `calculator` and `search_docs`. A host application must
parse and validate every request against an explicit allowlist, validate its
arguments, and return the tool result to the model. Never execute model output
as shell commands, Python, or SQL. Training a tool-request format does not
implement or authorize tool execution.
