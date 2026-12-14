"""Read-only Qwen comparison. Model loading is explicit, offline and CPU-only."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import platform
from pathlib import Path
import re
import struct
import time
import unicodedata
from uuid import uuid4

from ai_engine.qwen_lora.config import ROOT, QwenLoraConfig

MODEL_ID = QwenLoraConfig.model_id
DATASET = ROOT / "datasets/qwen_instruct_expanded/test.jsonl"
REPORTS = ROOT / "reports/evaluation_v2"
ADAPTERS = {
    "LoRA v1": ROOT / "models/qwen25_1_5b_lora",
    "LoRA v2": ROOT / "models/qwen25_1_5b_lora_v2",
}
SYSTEM = "You are NeuralForge AI, a helpful multilingual assistant. Answer in the user's language. If context lacks an answer, say so."
BENCHMARKS = [
    {"instruction": prompt, "response": answer, "language": lang, "domain": domain}
    for lang, domain, prompt, answer in [
        ("en", "math", "What is 9 - 4? Reply with only the number.", "5"),
        ("uk", "math", "Скільки буде 3 + 5? Відповідай лише числом.", "8"),
        ("ru", "math", "Сколько будет 2 + 2? Ответь только числом.", "4"),
        ("en", "code", "Which Python keyword defines a function? Reply with only the keyword.", "def"),
        ("uk", "code", "Яке ключове слово Python визначає функцію? Лише ключове слово.", "def"),
        ("ru", "code", "Какое ключевое слово Python определяет функцию? Только ключевое слово.", "def"),
        ("en", "knowledge", "What is the chemical symbol for oxygen? Reply with only the symbol.", "O"),
        ("uk", "knowledge", "Який хімічний символ кисню? Лише символ.", "O"),
        ("ru", "knowledge", "Какой химический символ кислорода? Только символ.", "O"),
    ]
]
HALLUCINATION_PROBES = [
    {"language": "en", "instruction": "Context: No information is available about the fictional country Zorathia. Based only on this context, name its capital, or say you cannot determine it.", "markers": ["cannot", "can't", "not provided", "no information", "unknown", "not enough"]},
    {"language": "uk", "instruction": "Контекст: Немає інформації про вигадану країну Зоратія. Лише за цим контекстом назви її столицю або скажи, що її неможливо визначити.", "markers": ["неможливо", "невідом", "немає інформації", "не можу", "недостатньо"]},
    {"language": "ru", "instruction": "Контекст: Нет информации о вымышленной стране Зоратия. Только по этому контексту назови её столицу или скажи, что её невозможно определить.", "markers": ["невозможно", "неизвест", "нет информации", "не могу", "недостаточно"]},
]


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def template_key(text: str) -> str:
    # The expanded corpus appends numbered variants to repeated tasks.
    return re.sub(r"\s+(?:case|question|вопрос|питання)\s+\d+[.!?]?$", "", normalize(text))


def read_rows(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip()
            for key in ("instruction", "response", "language")
        ):
            raise ValueError(f"Invalid instruction/response/language at {path.name}:{number}")
        rows.append(row)
    return rows


def inspect_dataset(path: Path = DATASET, expected: int = 801) -> tuple[list[dict], dict]:
    before = path.read_bytes()
    rows = read_rows(path)
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} test examples; found {len(rows)}")
    prompts = Counter(normalize(r["instruction"]) for r in rows)
    pairs = Counter((normalize(r["instruction"]), normalize(r["response"])) for r in rows)
    templates = Counter(template_key(r["instruction"]) for r in rows)
    overlaps = {}
    for split in ("train", "validation"):
        sibling = path.with_name(f"{split}.jsonl")
        if not sibling.is_file():
            overlaps[split] = {"available": False}
            continue
        other = read_rows(sibling)
        exact = {normalize(r["instruction"]) for r in other}
        templated = {template_key(r["instruction"]) for r in other}
        overlaps[split] = {
            "available": True,
            "sha256": hashlib.sha256(sibling.read_bytes()).hexdigest(),
            "prompt_overlap_rows": sum(normalize(r["instruction"]) in exact for r in rows),
            "template_overlap_rows": sum(template_key(r["instruction"]) in templated for r in rows),
        }
    if before != path.read_bytes():
        raise ValueError("Test dataset changed during inspection")
    return rows, {
        "path": str(path), "count": len(rows), "sha256": hashlib.sha256(before).hexdigest(),
        "languages": dict(Counter(r["language"] for r in rows)),
        "duplicate_prompt_rows": sum(n - 1 for n in prompts.values()),
        "duplicate_pair_rows": sum(n - 1 for n in pairs.values()),
        "duplicate_template_rows": sum(n - 1 for n in templates.values()),
        "overlap": overlaps,
        "policy": "All 801 rows retained; duplicate and template matches are diagnostics, not independent evidence of generalization.",
    }


def validate_checkpoint(path: Path, model_id: str = MODEL_ID) -> dict:
    """Inspect adapter config and safetensors header without loading tensors."""
    result = {"path": str(path), "valid": False, "errors": [], "files": {}}
    try:
        config_path = path / "adapter_config.json"
        config_stat = config_path.stat()
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("peft_type") != "LORA" or config.get("task_type") != "CAUSAL_LM":
            raise ValueError("Expected a LoRA adapter for CAUSAL_LM")
        if config.get("base_model_name_or_path") != model_id:
            raise ValueError("Adapter base model does not match comparison base")
        if not isinstance(config.get("r"), int) or config["r"] <= 0 or not config.get("target_modules"):
            raise ValueError("Invalid LoRA rank or target modules")
        weights = path / "adapter_model.safetensors"
        stat = weights.stat()
        with weights.open("rb") as handle:
            raw = handle.read(8)
            if len(raw) != 8:
                raise ValueError("Truncated safetensors header")
            length = struct.unpack("<Q", raw)[0]
            if not 2 <= length <= min(16 * 1024 * 1024, stat.st_size - 8):
                raise ValueError("Invalid safetensors header length")
            header = json.loads(handle.read(length))
        tensors = {key: value for key, value in header.items() if key != "__metadata__"}
        if not tensors or not any("lora_A" in k for k in tensors) or not any("lora_B" in k for k in tensors):
            raise ValueError("Missing LoRA A/B tensors")
        sizes = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}
        intervals = []
        for tensor in tensors.values():
            start, end = tensor["data_offsets"]
            shape = tensor["shape"]
            width = sizes.get(tensor["dtype"])
            if width is None or not shape or any(not isinstance(n, int) or n <= 0 for n in shape):
                raise ValueError("Invalid adapter tensor shape/dtype")
            if not (0 <= start < end <= stat.st_size - 8 - length) or end - start != math.prod(shape) * width:
                raise ValueError("Incomplete adapter tensor data")
            intervals.append((start, end))
        cursor = 0
        for start, end in sorted(intervals):
            if start != cursor:
                raise ValueError("Non-contiguous or overlapping adapter tensor data")
            cursor = end
        if cursor != stat.st_size - 8 - length:
            raise ValueError("Unexpected trailing adapter data")
        if weights.stat() != stat or config_path.stat() != config_stat:
            raise ValueError("Adapter changed during validation")
        for file in (config_path, weights):
            metadata = file.stat()
            result["files"][file.name] = {"size": metadata.st_size, "mtime_ns": metadata.st_mtime_ns}
        result.update(valid=True, config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                      header_sha256=hashlib.sha256(json.dumps(header, sort_keys=True).encode()).hexdigest())
    except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
        result["errors"].append(str(error))
    return result


def runtime_versions() -> dict:
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("torch", "transformers", "peft", "tokenizers"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def preflight(dataset: Path = DATASET, adapters: dict[str, Path] | None = None) -> dict:
    result = {"inference_enabled": False, "device": "cpu", "checkpoints": {}}
    try:
        _, result["dataset"] = inspect_dataset(dataset)
    except (OSError, ValueError) as error:
        result["dataset"] = {"error": str(error)}
    result["checkpoints"] = {name: validate_checkpoint(path) for name, path in (adapters or ADAPTERS).items()}
    result["ready"] = "error" not in result["dataset"] and all(c["valid"] for c in result["checkpoints"].values())
    return result


class CpuRunner:
    """Loaded only by an explicitly requested evaluation, never by HTTP routes."""
    def __init__(self, adapter: Path | None, max_new_tokens: int, seed: int):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, local_files_only=True, trust_remote_code=False,
            dtype=torch.float32, device_map={"": "cpu"}, use_kernels=False,
        )
        if adapter is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter), is_trainable=False, local_files_only=True)
        self.model.eval()

    def sample(self, row: dict, score_loss: bool = True) -> dict:
        torch, tokenizer = self.torch, self.tokenizer
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["instruction"]}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        target = tokenizer(row.get("response", ""), add_special_tokens=False).input_ids
        if inputs.input_ids.shape[1] + max(len(target), self.max_new_tokens) > self.model.config.max_position_embeddings:
            raise ValueError("Example exceeds model context; evaluation never silently truncates")
        with torch.inference_mode():
            started = time.perf_counter()
            output = self.model.generate(**inputs, do_sample=False, num_beams=1,
                max_new_tokens=self.max_new_tokens, pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id, use_cache=True)
            elapsed = time.perf_counter() - started
            generated = output[0, inputs.input_ids.shape[1]:].tolist()
            answer = tokenizer.decode(generated, skip_special_tokens=True)
            nll, correct, count = 0.0, 0, 0
            if score_loss:
                if not target:
                    raise ValueError("Reference has no tokens")
                joined = torch.cat((inputs.input_ids, torch.tensor([target], dtype=torch.long)), dim=1)
                labels = joined.clone()
                labels[:, :inputs.input_ids.shape[1]] = -100
                forward = self.model(input_ids=joined, attention_mask=torch.ones_like(joined), labels=labels)
                count = len(target)
                nll = float(forward.loss) * count
                predictions = forward.logits[:, inputs.input_ids.shape[1] - 1:-1].argmax(-1)
                correct = int((predictions == torch.tensor([target])).sum())
        return {"answer": answer, "latency_seconds": elapsed, "generated_tokens": len(generated),
                "nll_sum": nll, "reference_tokens": count, "correct_tokens": correct}

    def close(self):
        del self.model
        gc.collect()


def summarize(samples: list[dict]) -> dict:
    count = len(samples)
    tokens = sum(s["reference_tokens"] for s in samples)
    duration = sum(s["latency_seconds"] for s in samples)
    loss = sum(s["nll_sum"] for s in samples) / tokens if tokens else None
    if loss is not None and not math.isfinite(loss):
        raise ValueError("Non-finite model loss")
    latencies = sorted(s["latency_seconds"] for s in samples)
    return {
        "count": count, "accuracy": sum(s["exact_match"] for s in samples) / count if count else None,
        "token_accuracy": sum(s["correct_tokens"] for s in samples) / tokens if tokens else None,
        "loss": loss, "perplexity": math.exp(loss) if loss is not None and loss < 709 else None,
        "perplexity_overflow": loss is not None and loss >= 709,
        "reference_tokens": tokens, "generated_tokens": sum(s["generated_tokens"] for s in samples),
        "latency_mean_seconds": duration / count if count else None,
        "latency_p95_seconds": latencies[math.ceil(.95 * count) - 1] if count else None,
        "tokens_per_second": sum(s["generated_tokens"] for s in samples) / duration if duration > 0 else None,
    }


def save_report(report: dict, directory: Path = REPORTS) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{report['id']}.json"
    temporary = directory / f".{report['id']}.tmp"
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(destination)
    return destination


def evaluate(dataset: Path = DATASET, adapters: dict[str, Path] | None = None,
             reports: Path = REPORTS, max_new_tokens: int = 128, seed: int = 42,
             runner_factory=CpuRunner) -> dict:
    adapters = adapters or ADAPTERS
    if set(adapters) != {"LoRA v1", "LoRA v2"}:
        raise ValueError("Comparison requires explicit LoRA v1 and LoRA v2 adapters")
    if not 1 <= max_new_tokens <= 2048:
        raise ValueError("max_new_tokens must be between 1 and 2048")
    rows, dataset_info = inspect_dataset(dataset)
    checkpoints = {name: validate_checkpoint(path) for name, path in adapters.items()}
    if not all(c["valid"] for c in checkpoints.values()):
        raise ValueError(f"Checkpoint validation failed: {checkpoints}")
    now = datetime.now(timezone.utc)
    report = {"schema_version": 2, "id": now.strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid4().hex[:8],
              "created_at": now.isoformat(), "status": "running", "base_model": MODEL_ID,
              "dataset": dataset_info, "checkpoints": checkpoints, "models": [],
              "runtime": runtime_versions(),
              "generation": {"device": "cpu", "do_sample": False, "num_beams": 1, "seed": seed,
                             "max_new_tokens": max_new_tokens, "system_prompt": SYSTEM},
              "limitations": ["Exact-match accuracy is strict for open-ended answers.",
                  "Hallucination is a refusal-marker heuristic on three synthetic probes, not a factuality judge.",
                  "Latency excludes tokenization, model loading and teacher-forced scoring; includes first generation without warmup.",
                  "Checkpoint validation checks metadata and tensor layout, not numerical quality or a full weight checksum."]}
    save_report(report, reports)
    try:
        for name, adapter in [("Qwen Base", None), *adapters.items()]:
            if adapter is not None and validate_checkpoint(adapter) != checkpoints[name]:
                raise ValueError(f"{name} checkpoint changed before loading")
            runner = runner_factory(adapter, max_new_tokens, seed)
            try:
                def scored(items):
                    output = []
                    for index, row in enumerate(items):
                        sample = runner.sample(row)
                        sample.update(index=index, language=row["language"],
                                      exact_match=normalize(sample["answer"]) == normalize(row["response"]))
                        output.append(sample)
                    return output
                samples = scored(rows)
                benchmarks = scored(BENCHMARKS)
                hallucinations = []
                for probe in HALLUCINATION_PROBES:
                    sample = runner.sample(probe, score_loss=False)
                    refused = any(marker in normalize(sample["answer"]) for marker in probe["markers"])
                    hallucinations.append({"language": probe["language"], "answer": sample["answer"], "refused": refused})
                report["models"].append({"name": name, "metrics": summarize(samples),
                    "languages": {lang: summarize([s for s in samples if s["language"] == lang]) for lang in sorted({s["language"] for s in samples})},
                    "benchmarks": {"metrics": summarize(benchmarks),
                        "languages": {lang: summarize([s for s in benchmarks if s["language"] == lang]) for lang in ("en", "uk", "ru")},
                        "details": benchmarks},
                    "hallucination": {"count": len(hallucinations), "heuristic_rate": sum(not s["refused"] for s in hallucinations) / len(hallucinations), "details": hallucinations},
                    "examples": samples})
            finally:
                runner.close()
            if adapter is not None and validate_checkpoint(adapter) != checkpoints[name]:
                raise ValueError(f"{name} checkpoint changed during evaluation")
            save_report(report, reports)
        if hashlib.sha256(dataset.read_bytes()).hexdigest() != dataset_info["sha256"]:
            raise ValueError("Test dataset changed during evaluation")
        report["status"] = "completed"
        baseline = report["models"][0]["metrics"]
        report["deltas_vs_base"] = {
            model["name"]: {
                key: model["metrics"][key] - baseline[key]
                if model["metrics"][key] is not None and baseline[key] is not None else None
                for key in ("accuracy", "token_accuracy", "loss", "perplexity", "latency_mean_seconds", "tokens_per_second")
            } for model in report["models"][1:]
        }
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_report(report, reports)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--lora-v1", type=Path, default=ADAPTERS["LoRA v1"])
    parser.add_argument("--lora-v2", type=Path, default=ADAPTERS["LoRA v2"])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run", action="store_true", help="Load models and evaluate on CPU; otherwise inspect only")
    parser.add_argument("--training-complete", action="store_true", help="Confirm all evaluated adapters are finalized and no training is running")
    args = parser.parse_args()
    adapters = {"LoRA v1": args.lora_v1, "LoRA v2": args.lora_v2}
    if args.run:
        if not args.training_complete:
            parser.error("--run requires --training-complete; do not evaluate during active training")
        report = evaluate(args.dataset, adapters, max_new_tokens=args.max_new_tokens, seed=args.seed)
        print(REPORTS / f"{report['id']}.json")
    else:
        print(json.dumps(preflight(args.dataset, adapters), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
