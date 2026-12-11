"""Instruction JSONL for Qwen chat fine-tuning."""

from __future__ import annotations

import json
from pathlib import Path

from datasets import Dataset

from ai_engine.qwen_lora.config import QwenLoraConfig
from ai_engine.qwen_lora.expand_dataset import (
    DEFAULT_OUT,
    write_expanded_corpus,
)


def write_qwen_instruction_corpus(
    output_dir: Path | None = None,
    *,
    target: int = 8000,
    rebuild: bool = False,
    include_hf: bool = True,
    expanded: bool = True,
) -> dict:
    """Ensure a train/validation(/test) corpus exists.

    By default builds the expanded 5k–10k multilingual set into
    ``datasets/qwen_instruct_expanded`` so smaller seed files used by an
    active training job are left untouched.
    """
    cfg = QwenLoraConfig()
    if output_dir is None:
        output_dir = DEFAULT_OUT if expanded else cfg.dataset_path
    output_dir = Path(output_dir)
    info = write_expanded_corpus(
        output_dir=output_dir,
        target=target,
        rebuild=rebuild,
        include_hf=include_hf,
    )
    paths = info.get("paths") or {
        "train": str(output_dir / "train.jsonl"),
        "validation": str(output_dir / "validation.jsonl"),
        "test": str(output_dir / "test.jsonl"),
    }
    # Path aliases for callers/tests (counts remain under *_count / total)
    info["train"] = paths["train"]
    info["validation"] = paths["validation"]
    info["test"] = paths["test"]
    info["count"] = int(info.get("total") or 0)
    return info


def _row_to_messages(row: dict) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are NeuralForge AI, a helpful multilingual assistant. "
                "Answer in the user's language. If context lacks an answer, say so."
            ),
        },
        {"role": "user", "content": row["instruction"]},
        {"role": "assistant", "content": row["response"]},
    ]


def load_messages_dataset(jsonl_path: Path) -> Dataset:
    rows = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            rows.append({"messages": _row_to_messages(raw)})
    if not rows:
        raise ValueError(f"Empty dataset: {jsonl_path}")
    return Dataset.from_list(rows)


def load_train_eval_datasets(
    dataset_dir: Path | None = None,
    *,
    ensure_expanded: bool = True,
) -> tuple[Dataset, Dataset]:
    cfg = QwenLoraConfig()
    dataset_dir = Path(dataset_dir) if dataset_dir else Path(cfg.dataset_path)
    train_path = dataset_dir / "train.jsonl"
    val_path = dataset_dir / "validation.jsonl"

    def _count(path: Path) -> int:
        if not path.is_file():
            return 0
        with open(path, encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    if ensure_expanded and (_count(train_path) < 1000 or _count(val_path) < 50):
        info = write_expanded_corpus(
            output_dir=dataset_dir,
            rebuild=False,
            include_hf=True,
        )
        paths = info.get("paths") or {}
        train_path = Path(paths.get("train", info.get("train", train_path)))
        val_path = Path(paths.get("validation", info.get("validation", val_path)))

    if not train_path.is_file() or not val_path.is_file():
        raise FileNotFoundError(
            f"Missing train/validation JSONL under {dataset_dir}. "
            "Run: python -m ai_engine.qwen_lora.expand_dataset --rebuild"
        )

    train = load_messages_dataset(train_path)
    val = load_messages_dataset(val_path)
    return train, val


def load_test_dataset(dataset_dir: Path | None = None) -> Dataset | None:
    cfg = QwenLoraConfig()
    dataset_dir = Path(dataset_dir) if dataset_dir else Path(cfg.dataset_path)
    test_path = dataset_dir / "test.jsonl"
    if not test_path.is_file():
        return None
    return load_messages_dataset(test_path)


if __name__ == "__main__":
    print(write_qwen_instruction_corpus())
