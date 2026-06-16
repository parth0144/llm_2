import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Union

import torch
from torch.utils.data import Dataset

from config import LABELS


PROMPT_TEMPLATE = """Classify the following prompt into one of:
cheap, mid, strong, premium, elite

Prompt:
{prompt}

Tier:
"""


def build_prompt(user_prompt: str) -> str:
    return PROMPT_TEMPLATE.format(prompt=user_prompt.strip())


def build_training_text(user_prompt: str, tier: str) -> str:
    return f"{build_prompt(user_prompt)}{tier.strip().lower()}"


def _extract_message(messages: List[Dict[str, str]], role: str) -> str:
    for message in messages:
        if message.get("role") == role:
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    raise ValueError(f"Missing non-empty {role!r} message")


def load_router_records(path: Union[str, Path]) -> List[Dict[str, str]]:
    path = Path(path)
    records: List[Dict[str, str]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc

            messages = row.get("messages")
            if not isinstance(messages, list):
                raise ValueError(f"Line {line_number}: expected a 'messages' list")

            user_prompt = _extract_message(messages, "user")
            tier = _extract_message(messages, "assistant").lower()
            if tier not in LABELS:
                raise ValueError(
                    f"Line {line_number}: label {tier!r} is not one of {LABELS}"
                )

            records.append(
                {
                    "prompt": user_prompt,
                    "tier": tier,
                    "input_text": build_prompt(user_prompt),
                    "text": build_training_text(user_prompt, tier),
                }
            )

    if not records:
        raise ValueError(f"No training rows found in {path}")

    return records


class RouterClassificationDataset(Dataset):
    def __init__(self, path: Union[str, Path], tokenizer, max_length: int):
        self.records = load_router_records(path)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        record = self.records[index]
        prompt_text = record["input_text"]
        label_text = record["tier"]

        prompt_ids = self.tokenizer(
            prompt_text,
            add_special_tokens=False,
        )["input_ids"]
        label_ids = self.tokenizer(
            label_text + self.tokenizer.eos_token,
            add_special_tokens=False,
        )["input_ids"]

        input_ids = prompt_ids + label_ids
        labels = [-100] * len(prompt_ids) + label_ids

        if len(input_ids) > self.max_length:
            overflow = len(input_ids) - self.max_length
            input_ids = input_ids[overflow:]
            labels = labels[overflow:]

        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


@dataclass
class CausalLMDataCollator:
    tokenizer: object

    def __call__(self, features: Iterable[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        features = list(features)
        input_ids = [feature["input_ids"] for feature in features]
        attention_mask = [feature["attention_mask"] for feature in features]
        labels = [feature["labels"] for feature in features]

        padded_inputs = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        padded_attention = torch.nn.utils.rnn.pad_sequence(
            attention_mask,
            batch_first=True,
            padding_value=0,
        )
        padded_labels = torch.nn.utils.rnn.pad_sequence(
            labels,
            batch_first=True,
            padding_value=-100,
        )

        return {
            "input_ids": padded_inputs,
            "attention_mask": padded_attention,
            "labels": padded_labels,
        }
