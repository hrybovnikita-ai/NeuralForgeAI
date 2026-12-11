import argparse
import json
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "datasets/raw"
PROCESSED_DIR = ROOT / "datasets/processed"


class DataCleaner:
    @staticmethod
    def normalize(text):
        text = unicodedata.normalize("NFC", text)
        text = text.replace("\r\n", "\n")
        text = text.replace("\x00", "")

        return text.strip()

    def clean(self, samples):
        cleaned = []
        seen = set()
        stats = {
            "total": len(samples),
            "invalid": 0,
            "duplicates": 0,
            "accepted": 0
        }

        for sample in samples:
            if not isinstance(sample, dict):
                stats["invalid"] += 1
                continue

            instruction = sample.get("instruction")
            response = sample.get("response")

            if not isinstance(instruction, str) or \
               not isinstance(response, str):

                stats["invalid"] += 1
                continue

            instruction = self.normalize(instruction)
            response = self.normalize(response)

            if not instruction or not response:
                stats["invalid"] += 1
                continue

            key = " ".join(
                instruction.casefold().split()
            )

            if key in seen:
                stats["duplicates"] += 1
                continue

            seen.add(key)
            cleaned.append({
                **sample,
                "instruction": instruction,
                "response": response
            })

            stats["accepted"] += 1
        return cleaned, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5000)
    args = parser.parse_args()

    source = RAW_DIR / f"dolly_{args.limit}.jsonl"
    with open(source, encoding="utf-8") as file:
        samples = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    cleaner = DataCleaner()
    cleaned, stats = cleaner.clean(samples)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output = PROCESSED_DIR / f"dolly_{args.limit}_cleaned.jsonl"
    with open(output, "x", encoding="utf-8") as file:
        for sample in cleaned:
            file.write(
                json.dumps(sample, ensure_ascii=False)
                + "\n"
            )

    print("\n===== Data Cleaning Report =====")

    for key, value in stats.items():
        print(f"{key}: {value}")

    print("\nSaved:", output)
    print("Data cleaning completed!")