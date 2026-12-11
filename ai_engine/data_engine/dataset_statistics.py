import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "datasets/processed"
REPORT_DIR = ROOT / "reports"


def calculate_statistics(samples):
    if not samples:
        raise ValueError("Dataset is empty")
    
    lengths = [
        sample["token_count"]
        for sample in samples
    ]

    categories = Counter(
        sample.get("category", "general")
        for sample in samples
    )

    return {
        "total_samples": len(samples),
        "total_tokens": sum(lengths),
        "min_tokens": min(lengths),
        "max_tokens": max(lengths),
        "average_tokens": round(mean(lengths), 2),
        "median_tokens": median(lengths),
        "categories": dict(categories)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    source = PROCESSED_DIR / (
        f"dolly_{args.limit}_validated_{args.max_length}.jsonl"
    )

    with open(source, encoding="utf-8") as file:
        samples = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    stats = calculate_statistics(samples)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output = REPORT_DIR / (
        f"dataset_statistics_{args.limit}_{args.max_length}.json"
    )

    output.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n===== Dataset Statistics =====")
    print(json.dumps(stats, indent=2))
    print("\nReport saved:", output)