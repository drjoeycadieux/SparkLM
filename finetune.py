import argparse
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ALLOWED_ROLES = {"system", "user", "assistant"}
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class CausalLMCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch


def parse_args():
    parser = argparse.ArgumentParser(description="LoRA fine-tune an open instruct model.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--train-file", required=True, help="JSONL file with a messages array per line.")
    parser.add_argument("--validation-file", help="Optional JSONL validation file in the same format.")
    parser.add_argument("--output-dir", default="outputs/sparklm-lora")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="Validate and tokenize the dataset without training.")
    args = parser.parse_args()

    if args.max_length < 1 or args.epochs <= 0 or args.batch_size < 1:
        parser.error("max-length, epochs, and batch-size must be positive")
    if args.gradient_accumulation_steps < 1:
        parser.error("gradient-accumulation-steps must be positive")
    for path in (args.train_file, args.validation_file):
        if path and not os.path.isfile(path):
            parser.error(f"data file does not exist: {path}")
    return args


def tokenize_dataset(path, tokenizer, max_length):
    dataset = load_dataset("json", data_files=path, split="train")
    if not len(dataset):
        raise ValueError(f"Dataset is empty: {path}")

    def tokenize_example(example):
        messages = example.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Each row must contain a non-empty 'messages' list")
        for message in messages:
            if (
                not isinstance(message, dict)
                or message.get("role") not in ALLOWED_ROLES
                or not isinstance(message.get("content"), str)
            ):
                raise ValueError("Each message needs an allowed role and string content")
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return tokenizer(text, truncation=True, max_length=max_length)

    return dataset.map(
        tokenize_example,
        remove_columns=dataset.column_names,
        desc=f"Tokenizing {path}",
    )


def main():
    args = parse_args()
    if not args.dry_run and not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU; use --dry-run to validate data on CPU.")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = tokenize_dataset(args.train_file, tokenizer, args.max_length)
    eval_dataset = (
        tokenize_dataset(args.validation_file, tokenizer, args.max_length)
        if args.validation_file
        else None
    )
    print(f"Tokenized {len(train_dataset)} training examples")
    if eval_dataset is not None:
        print(f"Tokenized {len(eval_dataset)} validation examples")
    if args.dry_run:
        return

    use_bf16 = torch.cuda.is_bf16_supported()
    model_dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=model_dtype,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=LORA_TARGET_MODULES,
        ),
    )
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        bf16=use_bf16,
        fp16=not use_bf16,
        eval_strategy="epoch" if eval_dataset is not None else "no",
        save_strategy="epoch",
        logging_steps=10,
        save_total_limit=2,
        report_to="none",
        optim="adamw_torch",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=CausalLMCollator(tokenizer),
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved LoRA adapter and tokenizer to '{args.output_dir}'")


if __name__ == "__main__":
    main()
