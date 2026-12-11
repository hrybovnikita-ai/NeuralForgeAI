import argparse
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = ROOT / "datasets/processed"
INSTRUCTION_DIR = ROOT / "datasets/instructions"


class DataPipeline:
    def __init__(self, seed=42):
        self.seed = seed

    def split(self, samples):
        if len(samples) < 10:
            raise ValueError("Dataset is too small")

        samples = list(samples)

        rng = random.Random(self.seed)
        rng.shuffle(samples)

        total = len(samples)

        train_end = int(total * 0.8)
        val_end = train_end + int(total * 0.1)

        return {
            "train": samples[:train_end],
            "validation": samples[train_end:val_end],
            "test": samples[val_end:]
        }

    def save(self, splits, output_dir):
        output_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        for name, samples in splits.items():
            path = output_dir / f"{name}.jsonl"
            with open(path, "x", encoding="utf-8") as file:
                for sample in samples:
                    file.write(
                        json.dumps(
                            sample,
                            ensure_ascii=False
                        ) + "\n"
                    )

            print(f"{name}: {len(samples)} samples")
            print("Saved:", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)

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

    pipeline = DataPipeline(seed=args.seed)
    splits = pipeline.split(samples)

    output_dir = INSTRUCTION_DIR / (
        f"dolly_{args.limit}_{args.max_length}"
    )

    print("\n===== NeuralForge Data Pipeline =====")

    pipeline.save(splits, output_dir)

    print("\nTotal samples:", len(samples))
    print("Data pipeline completed!")