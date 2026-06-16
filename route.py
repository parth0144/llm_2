import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Union

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
REPO_DIR = Path(__file__).resolve().parent

TIER_ROUTER_DIR = REPO_DIR / "router" / "outputs" / "router-lora"
MODEL_ROUTER_DIR = REPO_DIR / "model_router" / "outputs" / "model-router-lora"
MODEL_ROUTER_ADAPTER_NAME = "model_router"

TIER_LABELS = ["cheap", "mid", "strong", "premium", "elite"]

TIER_TO_MODEL_ROUTER_TIER = {
    "cheap": "cheap",
    "mid": "balanced",
    "strong": "premium",
    "premium": "premium",
    "elite": "reasoning",
    "balanced": "balanced",
    "reasoning": "reasoning",
    "coding": "coding",
}

MODEL_POOLS = {
    "cheap": [
        "gpt-5-nano",
        "gpt-5-mini",
        "gpt-5.4-nano",
        "gemini-3.1-flash-lite-preview",
    ],
    "balanced": [
        "gpt-5-mini",
        "gpt-5.4-mini",
        "gemini-2.5-flash",
        "gemini-3-flash-preview",
        "claude-sonnet-4-5@20250929",
    ],
    "premium": [
        "gpt-5",
        "gpt-5.4",
        "gpt-5.5",
        "gemini-2.5-pro",
        "claude-opus-4-6",
        "claude-opus-4-7",
    ],
    "reasoning": [
        "gpt-5.5",
        "gpt-5.4",
        "gemini-2.5-pro",
        "claude-opus-4-7",
    ],
    "coding": [
        "gpt-5.5",
        "gpt-5.4",
        "claude-sonnet-4-6",
        "claude-opus-4-7",
    ],
}

TIER_PROMPT_TEMPLATE = """Classify the following prompt into one of:
cheap, mid, strong, premium, elite

Prompt:
{prompt}

Tier:
"""


def build_tier_prompt(user_prompt: str) -> str:
    return TIER_PROMPT_TEMPLATE.format(prompt=user_prompt.strip())


def build_model_prompt(user_prompt: str, tier: str) -> str:
    return f"Tier: {tier.strip().lower()}\n\nPrompt: {user_prompt.strip()}\n\nModel:\n"


def resolve_model_router_adapter(adapter_root: Union[str, Path]) -> Path:
    adapter_root = Path(adapter_root)

    named_adapter = adapter_root / MODEL_ROUTER_ADAPTER_NAME

    if (named_adapter / "adapter_config.json").exists():
        return named_adapter

    return adapter_root


@torch.inference_mode()
def label_probabilities(
    model,
    tokenizer,
    prompt_text: str,
    labels: List[str],
) -> Dict[str, float]:

    device = model.get_input_embeddings().weight.device

    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False,
    )["input_ids"]

    label_id_lists = [
        tokenizer(label, add_special_tokens=False)["input_ids"]
        for label in labels
    ]

    examples = [
        prompt_ids + label_ids
        for label_ids in label_id_lists
    ]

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

    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    ).logits

    log_probs = torch.log_softmax(
        logits[:, :-1, :],
        dim=-1,
    )

    scores = []

    label_start = len(prompt_ids) - 1

    for row, label_ids in enumerate(label_id_lists):
        total = torch.tensor(0.0, device=device)

        for offset, token_id in enumerate(label_ids):
            total = total + log_probs[
                row,
                label_start + offset,
                token_id,
            ]

        scores.append(total / max(len(label_ids), 1))

    probs = (
        torch.softmax(torch.stack(scores), dim=0)
        .detach()
        .float()
        .cpu()
        .tolist()
    )

    return dict(zip(labels, probs))


def predict_tier(
    model,
    tokenizer,
    user_prompt: str,
) -> Dict[str, Union[float, str]]:

    probabilities = label_probabilities(
        model=model,
        tokenizer=tokenizer,
        prompt_text=build_tier_prompt(user_prompt),
        labels=TIER_LABELS,
    )

    tier = max(probabilities, key=probabilities.get)

    return {
        "tier": tier,
        "confidence": round(float(probabilities[tier]), 4),
    }


def predict_model(
    model,
    tokenizer,
    user_prompt: str,
    tier: str,
) -> Dict[str, Union[float, str]]:

    model_router_tier = TIER_TO_MODEL_ROUTER_TIER[tier]

    candidates = MODEL_POOLS[model_router_tier]

    probabilities = label_probabilities(
        model=model,
        tokenizer=tokenizer,
        prompt_text=build_model_prompt(
            user_prompt,
            model_router_tier,
        ),
        labels=candidates,
    )

    target_model = max(probabilities, key=probabilities.get)

    return {
        "tier": model_router_tier,
        "model": target_model,
        "confidence": round(float(probabilities[target_model]), 4),
    }


class TwoStageRouter:

    def __init__(
        self,
        tier_router_dir=TIER_ROUTER_DIR,
        model_router_dir=MODEL_ROUTER_DIR,
    ):

        self.device = (
            "mps"
            if torch.backends.mps.is_available()
            else "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(f"Loading base model on {self.device}...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            BASE_MODEL,
            use_fast=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        ).to(self.device)

        print("Loading tier adapter...")

        self.model = PeftModel.from_pretrained(
            self.model,
            str(tier_router_dir),
            adapter_name="tier",
        )

        print("Loading model router adapter...")

        self.model.load_adapter(
            str(resolve_model_router_adapter(model_router_dir)),
            adapter_name="model",
        )

        self.model.eval()

        print("Router ready.")

    def route(
        self,
        user_prompt: str,
    ) -> Dict[str, Union[float, str]]:

        start = time.perf_counter()

        self.model.set_adapter("tier")

        tier_result = predict_tier(
            self.model,
            self.tokenizer,
            user_prompt,
        )

        self.model.set_adapter("model")

        model_result = predict_model(
            self.model,
            self.tokenizer,
            user_prompt,
            tier_result["tier"],
        )

        result = {
            "prompt": user_prompt,
            "tier": model_result["tier"],
            "model": model_result["model"],
            "tier_confidence": tier_result["confidence"],
            "model_confidence": model_result["confidence"],
            "latency_seconds": round(
                time.perf_counter() - start,
                3,
            ),
        }

        if tier_result["tier"] != model_result["tier"]:
            result["tier_router_label"] = tier_result["tier"]

        return result


def main():

    parser = argparse.ArgumentParser(
        description="Route a prompt to tier and model."
    )

    parser.add_argument(
        "--prompt",
        help="Prompt to route.",
    )

    parser.add_argument(
        "--tier-router-dir",
        default=str(TIER_ROUTER_DIR),
    )

    parser.add_argument(
        "--model-router-dir",
        default=str(MODEL_ROUTER_DIR),
    )

    args = parser.parse_args()

    router = TwoStageRouter(
        tier_router_dir=args.tier_router_dir,
        model_router_dir=args.model_router_dir,
    )

    if args.prompt:
        print(
            json.dumps(
                router.route(args.prompt),
                indent=2,
            )
        )
        return

    print(
        "\nRouter loaded. Type 'exit' to quit.\n"
    )

    while True:

        user_prompt = input("Prompt:\n").strip()

        if not user_prompt:
            continue

        if user_prompt.lower() in {
            "exit",
            "quit",
            "q",
        }:
            break

        print(
            json.dumps(
                router.route(user_prompt),
                indent=2,
            )
        )
        print()


if __name__ == "__main__":
    main()