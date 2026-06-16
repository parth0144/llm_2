import argparse
from collections import Counter
from pathlib import Path

from config import TRAIN_FILE, VALID_FILE
from dataset import load_model_router_records


def validate(path: Path) -> None:
    records = load_model_router_records(path)
    tiers = Counter(record["tier"] for record in records)
    models = Counter(record["target_model"] for record in records)
    print(f"{path}: {len(records)} rows")
    print(f"  tiers: {dict(sorted(tiers.items()))}")
    print(f"  models: {dict(sorted(models.items()))}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate model-router JSONL files.")
    parser.add_argument("paths", nargs="*", type=Path, default=[TRAIN_FILE, VALID_FILE])
    args = parser.parse_args()

    for path in args.paths:
        validate(path)


if __name__ == "__main__":
    main()
