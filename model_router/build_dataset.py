import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

from config import SOURCE_TRAIN_FILE, SOURCE_VALID_FILE, TRAIN_FILE, VALID_FILE
from dataset import build_prompt
from routing_rules import choose_target_model, extract_prompt_and_tier, validate_record


TASK_BANK = {
    "cheap": [
        "Extract all email addresses and phone numbers from this support transcript.",
        "Classify these customer messages into billing, technical, or cancellation.",
        "Reformat this JSON payload into a strict CSV with stable column order.",
        "Convert this short policy note into a concise checklist.",
        "Scan 500 short titles and flag duplicates with very low latency.",
        "Normalize names, dates, and addresses from these records.",
        "Rewrite this brief announcement for clarity without adding new facts.",
        "Label each sentence as positive, negative, or neutral.",
    ],
    "balanced": [
        "Summarize this meeting transcript and extract owners, deadlines, and action items.",
        "Compare these three vendor responses and produce a compact recommendation.",
        "Scan a long support thread and identify the customer-impacting issues.",
        "Draft a practical rollout checklist for a medium-complexity feature.",
        "Turn this product requirements note into implementation tickets.",
        "Review this onboarding guide for gaps and confusing steps.",
        "Synthesize a weekly project update from several short status notes.",
        "Create a structured answer for a general assistant request with moderate context.",
    ],
    "premium": [
        "Write a research report comparing retrieval strategies across multiple documents.",
        "Design a high-stakes architecture recommendation for a production platform.",
        "Analyze stakeholder tradeoffs for an ambiguous product strategy decision.",
        "Synthesize a technical memo from benchmark results, docs, and incident notes.",
        "Plan a consequential migration with risks, rollback paths, and decision criteria.",
        "Evaluate a complex compliance workflow and explain operational implications.",
        "Create a polished executive recommendation from conflicting source material.",
        "Reason through a difficult system design problem with concrete tradeoffs.",
    ],
    "reasoning": [
        "Solve a proof-like planning problem with many constraints and edge cases.",
        "Build a strategic plan after reading several long policy and research documents.",
        "Analyze a complex causal question and separate evidence from assumptions.",
        "Resolve an ambiguous architecture decision under reliability and cost constraints.",
        "Produce a deep multi-document synthesis for a knowledge-intensive research task.",
        "Design a long-term platform strategy with second-order risks and dependencies.",
        "Work through a competitive programming style problem and explain the algorithm.",
        "Evaluate a large-context legal-style document set for hidden contradictions.",
    ],
    "coding": [
        "Build a patch for this SWE-Bench issue and explain the root cause.",
        "Investigate a multi-file regression and implement a production-quality fix.",
        "Review this repository for correctness bugs and propose targeted patches.",
        "Refactor this service boundary while preserving behavior and tests.",
        "Design an agentic coding plan for a failing CI workflow across multiple modules.",
        "Solve a competitive programming problem with a rigorous implementation.",
        "Debug a distributed backend reliability issue from logs and code snippets.",
        "Create a code review for a risky database migration.",
    ],
}

CONTEXTS = [
    "For an internal platform team",
    "For a production launch",
    "Under tight budget constraints",
    "As a senior engineer",
    "For a customer-facing workflow",
    "For a research-heavy review",
]

QUALIFIERS = [
    "Prefer concrete steps over background.",
    "Include risks, tradeoffs, and a concrete recommendation.",
    "Keep the output structured and concise.",
    "Call out assumptions only when they affect the decision.",
    "Prioritize correctness over speed.",
    "Use the smallest model that can handle the task well.",
]


def iter_jsonl(path: Path) -> Iterable[Dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def get_message(row: Dict[str, object], role: str) -> str:
    for message in row.get("messages", []):
        if message.get("role") == role:
            return message["content"]
    raise ValueError(f"Missing {role!r} message")


def to_chat_record(prompt: str, tier: str, target_model: str) -> Dict[str, object]:
    record = {
        "prompt": prompt.strip(),
        "tier": tier,
        "target_model": target_model,
    }
    validate_record(record)
    return {
        "messages": [
            {"role": "user", "content": build_prompt(record["prompt"], tier).rstrip()},
            {"role": "assistant", "content": target_model},
        ]
    }


def convert_source(path: Path) -> List[Dict[str, object]]:
    converted = []
    for row in iter_jsonl(path):
        parsed = extract_prompt_and_tier(get_message(row, "user"))
        prompt = parsed["prompt"]
        tier = parsed["tier"]
        target_model = choose_target_model(prompt, tier)
        converted.append(to_chat_record(prompt, tier, target_model))
    return converted


def generate_synthetic(multiplier: int, seed: int) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    records = []
    for tier, tasks in TASK_BANK.items():
        for index in range(multiplier):
            task = tasks[index % len(tasks)]
            context = CONTEXTS[(index + len(tier)) % len(CONTEXTS)]
            qualifier = QUALIFIERS[(index * 3 + len(task)) % len(QUALIFIERS)]
            emphasis = rng.choice(
                [
                    "The answer should optimize for the model's known strengths.",
                    "Avoid overpaying when a smaller variant is sufficient.",
                    "Route to a frontier model only when the task needs it.",
                    "The prompt may contain distracting wording; infer the actual workload.",
                ]
            )
            prompt = f"{context}, {task} {qualifier} {emphasis}"
            target_model = choose_target_model(prompt, tier)
            records.append(to_chat_record(prompt, tier, target_model))
    return records


def write_jsonl(path: Path, records: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def summarize(records: List[Dict[str, object]]) -> str:
    tiers = Counter()
    models = Counter()
    for record in records:
        user = get_message(record, "user")
        model = get_message(record, "assistant")
        tier = user.splitlines()[0].replace("Tier:", "", 1).strip()
        tiers[tier] += 1
        models[model] += 1
    return (
        f"rows={len(records)}\n"
        f"tiers={dict(sorted(tiers.items()))}\n"
        f"models={dict(sorted(models.items()))}"
    )


def split_synthetic_by_tier(
    records: List[Dict[str, object]],
    valid_fraction: float = 0.1,
) -> tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for record in records:
        user = get_message(record, "user")
        tier = user.splitlines()[0].replace("Tier:", "", 1).strip()
        grouped.setdefault(tier, []).append(record)

    train_records = []
    valid_records = []
    for tier_records in grouped.values():
        valid_size = max(1, int(len(tier_records) * valid_fraction))
        valid_records.extend(tier_records[:valid_size])
        train_records.extend(tier_records[valid_size:])
    return train_records, valid_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Adapter 2 model-router datasets.")
    parser.add_argument("--source-train", type=Path, default=SOURCE_TRAIN_FILE)
    parser.add_argument("--source-valid", type=Path, default=SOURCE_VALID_FILE)
    parser.add_argument("--train-out", type=Path, default=TRAIN_FILE)
    parser.add_argument("--valid-out", type=Path, default=VALID_FILE)
    parser.add_argument("--synthetic-per-tier", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_records = convert_source(args.source_train)
    valid_records = convert_source(args.source_valid)
    synthetic = generate_synthetic(args.synthetic_per_tier, args.seed)

    # Keep evaluation focused on held-out source examples plus a stratified synthetic slice.
    synthetic_train, synthetic_valid = split_synthetic_by_tier(synthetic)
    train_records.extend(synthetic_train)
    valid_records.extend(synthetic_valid)

    write_jsonl(args.train_out, train_records)
    write_jsonl(args.valid_out, valid_records)

    print(f"Wrote {args.train_out}\n{summarize(train_records)}")
    print(f"\nWrote {args.valid_out}\n{summarize(valid_records)}")


if __name__ == "__main__":
    main()
