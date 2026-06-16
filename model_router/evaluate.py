import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from config import OUTPUT_DIR, VALID_FILE
from dataset import load_model_router_records
from predict import load_model_and_tokenizer, predict_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained model-router adapter.")
    parser.add_argument("--data", type=Path, default=VALID_FILE)
    parser.add_argument("--adapter-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--limit", type=int, default=0, help="Optional row limit for quick smoke tests.")
    args = parser.parse_args()

    records = load_model_router_records(args.data)
    if args.limit:
        records = records[: args.limit]

    model, tokenizer = load_model_and_tokenizer(args.adapter_dir)
    correct = 0
    by_tier = defaultdict(lambda: Counter(total=0, correct=0))
    confusion = Counter()

    for record in records:
        prediction = predict_model(model, tokenizer, record["prompt"], record["tier"])
        expected = record["target_model"]
        predicted = prediction["model"]
        is_correct = predicted == expected
        correct += int(is_correct)
        by_tier[record["tier"]]["total"] += 1
        by_tier[record["tier"]]["correct"] += int(is_correct)
        if not is_correct:
            confusion[(expected, predicted)] += 1

    total = len(records)
    result = {
        "rows": total,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "by_tier": {
            tier: {
                "rows": counts["total"],
                "accuracy": round(counts["correct"] / counts["total"], 4),
            }
            for tier, counts in sorted(by_tier.items())
        },
        "top_confusions": [
            {"expected": expected, "predicted": predicted, "count": count}
            for (expected, predicted), count in confusion.most_common(20)
        ],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
