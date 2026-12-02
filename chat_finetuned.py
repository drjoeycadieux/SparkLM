import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from finetune import DEFAULT_MODEL


SYSTEM_PROMPT = (
    "You are a helpful assistant. If unsure, say so. "
    "You may request only the calculator or search_docs tool using a JSON object. "
    "Tool requests are displayed as text and are never executed automatically."
)


def parse_args():
    parser = argparse.ArgumentParser(description="Chat with a saved LoRA adapter.")
    parser.add_argument("--adapter-dir", required=True, help="Directory created by finetune.py")
    parser.add_argument("--base-model", default=DEFAULT_MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--prompt", help="Send one prompt and exit instead of starting interactive chat.")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("max-new-tokens must be positive")
    return args


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Loading this model requires a CUDA GPU in this test workflow.")

    use_bf16 = torch.cuda.is_bf16_supported()
    model_dtype = torch.bfloat16 if use_bf16 else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=model_dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("Chat ready. Type /quit to exit.")
    while True:
        prompt = args.prompt if args.prompt is not None else input("\nYou: ").strip()
        if not prompt:
            if args.prompt is not None:
                return
            continue
        if prompt == "/quit":
            return

        messages.append({"role": "user", "content": prompt})
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = {name: tensor.to(model.device) for name, tensor in inputs.items()}
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
            )
        answer = tokenizer.decode(
            output[0, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()
        print(f"\nAssistant: {answer}")
        messages.append({"role": "assistant", "content": answer})
        if args.prompt is not None:
            return


if __name__ == "__main__":
    main()
