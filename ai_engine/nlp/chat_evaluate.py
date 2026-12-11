import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
import torch
from ai_engine.nlp.chat_generate import NeuralForgeChat
from ai_engine.nlp.sft_training import DEFAULT_DATA, TOKENIZER_PATH, fingerprint, evaluate as evaluate_loss
from ai_engine.nlp.instruction_dataset import InstructionDataset, IGNORE_INDEX
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[2]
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


def evaluate(smoke=False, checkpoint=None, dataset_dir=DEFAULT_DATA,
             tokenizer_path=TOKENIZER_PATH, batch_size=2, output=None,
             generation=False):

    torch.manual_seed(42)

    chat = NeuralForgeChat(smoke=smoke, checkpoint=checkpoint, tokenizer_path=tokenizer_path)
    data_path = Path(dataset_dir) / "test.jsonl"
    output = Path(output) if output else REPORT_DIR / f"{chat.checkpoint_path.stem}_test_evaluation.json"
    if output.exists():
        raise FileExistsError(f"Report already exists: {output}")
    dataset = InstructionDataset(data_path, chat.tokenizer, chat.context_length)
    loss = evaluate_loss(chat.model, DataLoader(dataset, batch_size=batch_size),
                         torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX), chat.device)
    metrics = {"checkpoint": str(chat.checkpoint_path), "split": "test",
               "dataset_fingerprint": fingerprint(data_path), "samples": len(dataset),
               "loss": loss, "perplexity": math.exp(min(loss, 100))}
    if not generation:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps(metrics, indent=2))
        return metrics

    with open(data_path, encoding="utf-8") as file:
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
            top_p=1.0,
            system=sample.get("system")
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
        **metrics,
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

    output.parent.mkdir(parents=True, exist_ok=True)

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
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--generation", action="store_true", help="Also calculate greedy-generation exact match and F1")
    args = parser.parse_args()

    torch.set_num_threads(args.cpu_threads)
    evaluate(smoke=args.smoke, checkpoint=args.checkpoint, dataset_dir=args.dataset_dir,
             tokenizer_path=args.tokenizer, batch_size=args.batch_size,
             output=args.output, generation=args.generation)
