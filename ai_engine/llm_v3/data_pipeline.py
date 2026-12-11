import hashlib
import json
import re
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets" / "llm_v3"

LANGUAGES = ["en", "ru", "uk"]


class DataPipeline:
    def __init__(self, limit_per_language=10000):
        self.limit = limit_per_language
        self.seen = set()
        DATA_DIR.mkdir(parents=True, exist_ok=True)

    def clean_text(self, text):
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def download(self, language):
        dataset = load_dataset(
            "wikimedia/wikipedia",
            f"20231101.{language}",
            split="train",
            streaming=True
        )

        count = 0

        for item in tqdm(dataset, desc=language):
            text = self.clean_text(item["text"])

            if len(text) < 200:
                continue

            fingerprint = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()

            if fingerprint in self.seen:
                continue

            self.seen.add(fingerprint)

            yield {
                "text": text,
                "language": language,
                "source": "Wikipedia",
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "license": "CC BY-SA 4.0",
                "fingerprint": fingerprint
            }

            count += 1

            if count >= self.limit:
                break

    def run(self):
        train_count = 0
        validation_count = 0

        with (
            open(DATA_DIR / "train.jsonl", "x", encoding="utf-8") as train,
            open(DATA_DIR / "validation.jsonl", "x", encoding="utf-8") as val
        ):
            for language in LANGUAGES:
                for item in self.download(language):
                    line = json.dumps(
                        item, ensure_ascii=False
                    ) + "\n"

                    if int(item["fingerprint"][:8], 16) % 10 == 0:
                        val.write(line)
                        validation_count += 1
                    else:
                        train.write(line)
                        train_count += 1

        print("Training documents:", train_count)
        print("Validation documents:", validation_count)
        print("Dataset preparation completed")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()

    if args.limit < 1:
        parser.error("--limit must be positive")

    pipeline = DataPipeline(args.limit)
    pipeline.run()
