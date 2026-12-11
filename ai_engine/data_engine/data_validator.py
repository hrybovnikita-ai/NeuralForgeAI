import argparse
import json
from pathlib import Path

from ai_engine.nlp.bpe_tokenizer import NeuralForgeBPETokenizer
from ai_engine.nlp.chat_template import ChatTemplate


ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = ROOT / "datasets/processed"
TOKENIZER_PATH = ROOT / "models/llm_v2_tokenizer.json"


class DataValidator:
    def __init__(self, max_length=128):
        if max_length < 1:
            raise ValueError("Invalid sequence length")
        self.max_length = max_length
        self.tokenizer = NeuralForgeBPETokenizer()
        self.tokenizer.load(TOKENIZER_PATH)

    def validate(self, samples):
        accepted = []
        stats = {
            "total": len(samples),
            "accepted": 0,
            "too_long": 0,
            "invalid": 0
        }

        for sample in samples:
            instruction = sample.get("instruction")
            response = sample.get("response")

            if not isinstance(instruction, str) or \
               not isinstance(response, str):
                stats["invalid"] += 1
                continue

            if not instruction.strip() or not response.strip():
                stats["invalid"] += 1
                continue

            prompt = ChatTemplate.format_prompt(
                user=instruction,
                system=sample.get("system")
            )

            prompt_ids = self.tokenizer.encode(prompt)

            response_ids = self.tokenizer.encode(
                " " + response
            )

            if not response_ids:
                stats["invalid"] += 1
                continue

            total_tokens = (
                len(prompt_ids)
                + len(response_ids)
                + 2
            )

            if total_tokens > self.max_length + 1:

                stats["too_long"] += 1
                continue

            accepted.append({
                **sample,
                "token_count": total_tokens
            })

            stats["accepted"] += 1

        return accepted, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()
    source = PROCESSED_DIR / (
        f"dolly_{args.limit}_cleaned.jsonl"
    )

    with open(source, encoding="utf-8") as file:
        samples = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    validator = DataValidator(
        max_length=args.max_length
    )

    accepted, stats = validator.validate(samples)
    if not accepted:
        raise ValueError("No valid samples")

    output = PROCESSED_DIR / (
        f"dolly_{args.limit}_validated_{args.max_length}.jsonl"
    )

    with open(output, "x", encoding="utf-8") as file:
        for sample in accepted:
            file.write(
                json.dumps(sample, ensure_ascii=False)
                + "\n"
            )

    print("\n===== Data Validation Report =====")

    for key, value in stats.items():
        print(f"{key}: {value}")

    print("\nVocabulary:", validator.tokenizer.vocab_size)
    print("Max sequence length:", args.max_length)
    print("Saved:", output)
    print("Data validation completed!")