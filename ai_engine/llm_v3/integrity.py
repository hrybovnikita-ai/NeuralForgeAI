"""Checkpoint / tokenizer / dataset integrity helpers for NeuralForge LLM v3."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ai_engine.llm_v3.dataset import MODEL_DIR, file_fingerprint


SPECIAL_TOKENS = (
    "<PAD>",
    "<UNK>",
    "<BOS>",
    "<EOS>",
    "<SYSTEM>",
    "<USER>",
    "<ASSISTANT>",
)


def tokenizer_fingerprint(tokenizer_path: Path | str = MODEL_DIR / "tokenizer.json") -> str:
    return file_fingerprint(Path(tokenizer_path))


def verify_tokenizer_specials(tokenizer_path: Path | str = MODEL_DIR / "tokenizer.json") -> dict:
    from tokenizers import Tokenizer

    path = Path(tokenizer_path)
    tok = Tokenizer.from_file(str(path))
    missing = [t for t in SPECIAL_TOKENS if tok.token_to_id(t) is None]
    if missing:
        raise ValueError(f"Tokenizer missing special tokens: {missing}")
    # Round-trip stability for multilingual + code snippets
    samples = [
        "Artificial intelligence.",
        "Что такое машинное обучение?",
        "Що таке штучний інтелект?",
        "def hello():\n    return 42\n",
    ]
    unstable: list[str] = []
    for text in samples:
        ids = tok.encode(text).ids
        decoded = tok.decode(ids)
        if decoded != text:
            unstable.append(text)
    return {
        "path": str(path.resolve()),
        "fingerprint": tokenizer_fingerprint(path),
        "vocab_size": tok.get_vocab_size(),
        "specials_ok": True,
        "roundtrip_ok": not unstable,
        "unstable_samples": unstable,
    }


def combine_fingerprints(*parts: str) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode("utf-8"))
        digest.update(b"|")
    return digest.hexdigest()


def verify_checkpoint_compatibility(
    checkpoint_path: Path | str,
    tokenizer_path: Path | str = MODEL_DIR / "tokenizer.json",
    expected_dataset_fp: str | None = None,
    strict: bool = True,
) -> dict:
    import torch

    from ai_engine.llm_v3.config import ModelConfig

    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    tok_info = verify_tokenizer_specials(tokenizer_path)
    issues: list[str] = []

    ckpt_tok = ckpt.get("tokenizer_fingerprint")
    if ckpt_tok and ckpt_tok != tok_info["fingerprint"]:
        msg = (
            f"Tokenizer fingerprint mismatch: checkpoint={ckpt_tok[:16]}... "
            f"current={tok_info['fingerprint'][:16]}..."
        )
        if strict:
            raise ValueError(msg)
        issues.append(msg)

    ckpt_fp = ckpt.get("dataset_fingerprint")
    if expected_dataset_fp and ckpt_fp and ckpt_fp != expected_dataset_fp:
        msg = (
            f"Dataset fingerprint mismatch: checkpoint={ckpt_fp[:16]}... "
            f"current={expected_dataset_fp[:16]}..."
        )
        if strict:
            raise ValueError(msg)
        issues.append(msg)

    cfg = ckpt.get("model_config") or {}
    if cfg:
        ModelConfig(**cfg)  # validates dimensions

    report = {
        "checkpoint": str(path.resolve()),
        "step": ckpt.get("step"),
        "best_val_loss": ckpt.get("best_val_loss"),
        "dataset_fingerprint": ckpt_fp,
        "tokenizer_fingerprint": ckpt_tok,
        "tokenizer": tok_info,
        "model_config": cfg,
        "issues": issues,
        "compatible": not issues,
    }
    return report


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
