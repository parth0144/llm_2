import json
import time
from typing import Dict, Union

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import BASE_MODEL, LABELS, OUTPUT_DIR
from dataset import build_prompt


def load_model_and_tokenizer():
    start = time.perf_counter()
    print("Loading router model...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, OUTPUT_DIR)
    model.eval()

    elapsed = time.perf_counter() - start
    print(f"Loaded in {elapsed:.1f}s. Enter prompts below; blank line exits.\n")
    return model, tokenizer


@torch.inference_mode()
def label_probabilities(model, tokenizer, prompt_text: str) -> Dict[str, float]:
    device = model.get_input_embeddings().weight.device
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    label_id_lists = [
        tokenizer(label, add_special_tokens=False)["input_ids"] for label in LABELS
    ]

    examples = [prompt_ids + label_ids for label_ids in label_id_lists]
    max_length = max(len(example) for example in examples)
    pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    input_ids = torch.full(
        (len(examples), max_length),
        pad_token_id,
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.zeros_like(input_ids)
    for row, example in enumerate(examples):
        input_ids[row, : len(example)] = torch.tensor(
            example,
            dtype=torch.long,
            device=device,
        )
        attention_mask[row, : len(example)] = 1

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)

    scores = []
    label_start = len(prompt_ids) - 1
    for row, label_ids in enumerate(label_id_lists):
        total = torch.tensor(0.0, device=device)
        for offset, token_id in enumerate(label_ids):
            total = total + log_probs[row, label_start + offset, token_id]
        scores.append(total / max(len(label_ids), 1))

    probs = torch.softmax(torch.stack(scores), dim=0).detach().float().cpu().tolist()
    return dict(zip(LABELS, probs))


@torch.inference_mode()
def predict_tier(model, tokenizer, user_prompt: str) -> Dict[str, Union[float, str]]:
    prompt_text = build_prompt(user_prompt)
    probabilities = label_probabilities(model, tokenizer, prompt_text)
    tier = max(probabilities, key=probabilities.get)

    return {
        "tier": tier,
        "confidence": round(float(probabilities[tier]), 4),
    }


def main():
    model, tokenizer = load_model_and_tokenizer()

    while True:
        user_prompt = input("Enter prompt:\n").strip()
        if not user_prompt:
            break

        start = time.perf_counter()
        result = predict_tier(model, tokenizer, user_prompt)
        result["latency_seconds"] = round(time.perf_counter() - start, 3)
        print(json.dumps(result, indent=2))
        print()


if __name__ == "__main__":
    main()
