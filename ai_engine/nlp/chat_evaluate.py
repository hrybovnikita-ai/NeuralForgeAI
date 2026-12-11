import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
import torch
from ai_engine.nlp.chat_generate import NeuralForgeChat


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets/instructions/validation.jsonl"
REPORT_DIR = ROOT / "reports"


def normalize(text):
    return re.findall(r"\w+", text.lower())


def exact_match(prediction, reference):
    return float(
        normalize(prediction) == normalize(reference)
    )


def f1_score(prediction, reference):

    predicted = normalize(prediction)
    expected = normalize(reference)

    if not predicted or not expected:
        return float(predicted == expected)

    common = Counter(predicted) & Counter(expected)
    overlap = sum(common.values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(predicted)
    recall = overlap / len(expected)

    return 2 * precision * recall / (
        precision + recall
    )


def evaluate(smoke=False):

    torch.manual_seed(42)

    chat = NeuralForgeChat(smoke=smoke)

    with open(DATA_PATH, encoding="utf-8") as file:
        samples = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if not samples:
        raise ValueError("Evaluation dataset is empty")

    results = []

    for index, sample in enumerate(samples, start=1):

        prompt = sample["instruction"]
        reference = sample["response"]

        start = time.perf_counter()

        prediction = chat.generate(
            prompt,
            max_new_tokens=80,
            temperature=0.7,
            top_k=1,
            top_p=1.0
        )

        elapsed = time.perf_counter() - start

        token_count = len(
            chat.tokenizer.encode(prediction)
        )

        result = {
            "prompt": prompt,
            "reference": reference,
            "prediction": prediction,
            "exact_match": exact_match(
                prediction, reference
            ),
            "f1": f1_score(
                prediction, reference
            ),
            "latency_seconds": elapsed,
            "output_tokens": token_count,
            "estimated_tokens_per_second": (
                token_count / max(elapsed, 1e-9)
            )
        }

        results.append(result)

        print(f"\nSample {index}/{len(samples)}")
        print("Question:", prompt)
        print("Expected:", reference)
        print("Generated:", prediction)
        print(f"F1: {result['f1']:.4f}")
        print(f"Latency: {elapsed:.3f}s")

    count = len(results)

    total_time = sum(
        r["latency_seconds"] for r in results
    )

    total_tokens = sum(
        r["output_tokens"] for r in results
    )

    report = {
        "model": (
            "NeuralForge LLM v2 SFT Smoke"
            if smoke else "NeuralForge LLM v2 SFT"
        ),
        "samples": count,
        "exact_match": sum(
            r["exact_match"] for r in results
        ) / count,
        "average_f1": sum(
            r["f1"] for r in results
        ) / count,
        "average_latency": total_time / count,
        "estimated_tokens_per_second": (
            total_tokens / max(total_time, 1e-9)
        ),
        "results": results
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output = REPORT_DIR / (
        "chat_smoke_evaluation.json"
        if smoke else "chat_evaluation.json"
    )

    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n===== Evaluation Results =====")

    for key, value in report.items():
        if key != "results":
            print(f"{key}: {value}")

    print("\nReport saved:", output)

    return report


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    evaluate(smoke=args.smoke)