import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Union

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import ADAPTER_NAME, BASE_MODEL, MODEL_POOLS, OUTPUT_DIR
from dataset import build_prompt
from routing_rules import normalize_tier


def resolve_adapter_paths(adapter_root: Union[str, Path]):
    adapter_root = Path(adapter_root)
    adapter_dir = adapter_root / ADAPTER_NAME
    if not (adapter_dir / "adapter_config.json").exists():
        adapter_dir = adapter_root

    tokenizer_dir = adapter_root
    if not (tokenizer_dir / "tokenizer_config.json").exists():
        tokenizer_dir = adapter_root.parent
    return adapter_dir, tokenizer_dir


def load_model_and_tokenizer(adapter_root: Union[str, Path] = OUTPUT_DIR):
    start = time.perf_counter()
    print("Loading model-router adapter...", flush=True)

    adapter_dir, tokenizer_dir = resolve_adapter_paths(adapter_root)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, use_fast=True)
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
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()

    elapsed = time.perf_counter() - start
    print(f"Loaded in {elapsed:.1f}s. Enter tier and prompt below; blank tier exits.\n")
    return model, tokenizer


@torch.inference_mode()
def label_probabilities(
    model,
    tokenizer,
    prompt_text: str,
    candidate_models: List[str],
) -> Dict[str, float]:
    device = model.get_input_embeddings().weight.device
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    label_id_lists = [
        tokenizer(label, add_special_tokens=False)["input_ids"]
        for label in candidate_models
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
    return dict(zip(candidate_models, probs))


@torch.inference_mode()
def predict_model(model, tokenizer, user_prompt: str, tier: str) -> Dict[str, Union[float, str]]:
    tier = normalize_tier(tier)
    candidates = MODEL_POOLS[tier]
    prompt_text = build_prompt(user_prompt, tier)
    probabilities = label_probabilities(model, tokenizer, prompt_text, candidates)
    target_model = max(probabilities, key=probabilities.get)

    return {
        "tier": tier,
        "model": target_model,
        "confidence": round(float(probabilities[target_model]), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Run Adapter 2 model-router inference.")
    parser.add_argument("--adapter-dir", default=str(OUTPUT_DIR))
    args = parser.parse_args()

    model, tokenizer = load_model_and_tokenizer(args.adapter_dir)

    while True:
        tier = input("Tier:\n").strip()
        if not tier:
            break
        user_prompt = input("Prompt:\n").strip()
        if not user_prompt:
            break

        start = time.perf_counter()
        result = predict_model(model, tokenizer, user_prompt, tier)
        result["latency_seconds"] = round(time.perf_counter() - start, 3)
        print(json.dumps(result, indent=2))
        print()


if __name__ == "__main__":
    main()
