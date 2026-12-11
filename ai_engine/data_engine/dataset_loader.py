import argparse
import json
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "datasets" / "raw"


class DatasetLoader:
    def __init__(self):
        RAW_DIR.mkdir(parents=True, exist_ok=True)

    def load_dolly(self, limit=5000):
        if limit < 1:
            raise ValueError("Limit must be positive")
        print("Loading Dolly dataset...")

        dataset = load_dataset(
            "databricks/databricks-dolly-15k",
            split="train",
            streaming=True
        )

        samples = []
        for item in tqdm(dataset.take(limit), total=limit):
            instruction = item.get("instruction", "").strip()
            response = item.get("response", "").strip()
            context = item.get("context", "").strip()

            if not instruction or not response:
                continue

            if context:
                instruction = (
                    f"Context:\n{context}\n\n"
                    f"Question: {instruction}"
                )

            samples.append({
                "instruction": instruction,
                "response": response,
                "category": item.get("category", "general"),
                "source": "databricks-dolly-15k"
            })

        print("Loaded samples:", len(samples))
        return samples

    def save_jsonl(self, samples, filename):
        if not samples:
            raise ValueError("No samples to save")
        path = RAW_DIR / filename

        if path.exists():
            raise FileExistsError(f"File already exists: {path}")

        with open(path, "w", encoding="utf-8") as file:
            for sample in samples:
                file.write(
                    json.dumps(
                        sample,
                        ensure_ascii=False
                    ) + "\n"
                )

        print("Dataset saved:", path)
        return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit", type=int, default=5000
    )

    args = parser.parse_args()
    loader = DatasetLoader()

    samples = loader.load_dolly(
        limit=args.limit
    )

    loader.save_jsonl(
        samples,
        f"dolly_{args.limit}.jsonl"
    )

    print("Dataset loading completed!")