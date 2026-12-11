"""Lightweight CPU tests for the Qwen LoRA engine (no GPU training)."""

from __future__ import annotations

from pathlib import Path

from ai_engine.qwen_lora.config import QwenLoraConfig
from ai_engine.qwen_lora.dataset import load_messages_dataset, write_qwen_instruction_corpus
from ai_engine.qwen_lora.train import bitsandbytes_available, build_peft_config


def test_config_defaults_fit_8gb():
    cfg = QwenLoraConfig()
    assert cfg.model_id.endswith("1.5B-Instruct")
    assert cfg.per_device_train_batch_size == 1
    assert cfg.gradient_accumulation_steps >= 8
    assert cfg.max_seq_len <= 768
    assert "expanded" in cfg.dataset_dir
    assert cfg.gradient_checkpointing is True
    assert cfg.lora_r >= 8


def test_write_and_load_dataset(tmp_path: Path):
    info = write_qwen_instruction_corpus(tmp_path, include_hf=False, target=5200)
    assert info["status"] == "created"
    assert info["total"] >= 5000
    ds = load_messages_dataset(Path(info["train"]))
    assert len(ds) >= 1000
    assert "messages" in ds[0]
    assert ds[0]["messages"][0]["role"] == "system"
    assert (tmp_path / "test.jsonl").is_file()


def test_peft_config_builds():
    peft_cfg = build_peft_config(QwenLoraConfig())
    assert peft_cfg.r == 16
    assert "q_proj" in peft_cfg.target_modules


def test_bitsandbytes_optional():
    # Must not raise; QLoRA is optional on Windows.
    assert isinstance(bitsandbytes_available(), bool)


def test_verify_compat_report():
    from ai_engine.qwen_lora.verify_compat import estimate_vram_gb, verify

    est = estimate_vram_gb(QwenLoraConfig())
    assert est["fits_8gb"] is True
    report = verify(device="cpu")
    assert report["model_id"].endswith("1.5B-Instruct")
    assert "recommended" in report


def test_sft_config_uses_warmup_steps_not_ratio(tmp_path: Path):
    """TRL 1.20 / Transformers 5.x: warmup_ratio is unsupported; warmup_steps only."""
    import dataclasses

    from trl import SFTConfig

    from ai_engine.qwen_lora.train import build_sft_config

    cfg = QwenLoraConfig(warmup_steps=5, max_steps=2, save_steps=2)
    args = build_sft_config(cfg, output_dir=tmp_path, device="cpu", smoke=True)
    field_names = {f.name for f in dataclasses.fields(SFTConfig)}
    assert "warmup_ratio" not in field_names or not hasattr(args, "warmup_ratio") or (
        getattr(args, "warmup_ratio", None) in (None, 0.0)
        and args.warmup_steps == 5
    )
    assert args.warmup_steps == 5
    dumped = args.to_dict()
    assert "warmup_ratio" not in dumped
    assert str(args.eval_strategy).lower().endswith("no")


def test_expanded_corpus_build_and_split(tmp_path: Path):
    from ai_engine.qwen_lora.expand_dataset import write_expanded_corpus

    info = write_expanded_corpus(
        output_dir=tmp_path,
        target=5200,
        include_hf=False,
        rebuild=True,
        seed=0,
    )
    assert info["total"] >= 5000
    assert info["train_count"] > info["validation_count"] > 0
    assert info["test_count"] > 0
    assert set(info["languages"]) >= {"en", "ru", "uk"}
    assert set(info["domains"]) >= {
        "programming",
        "mathematics",
        "general_knowledge",
    }
    train_n = sum(1 for _ in open(tmp_path / "train.jsonl", encoding="utf-8"))
    assert train_n == info["train_count"]


def test_compare_scoring_helpers():
    from ai_engine.qwen_lora.compare_eval import _score_answer, _score_refusal

    # Prompt-like false positive: "defines" contains "def"
    assert not _score_answer("The keyword that defines functions is...", ["zzz"])
    assert _score_answer("Use def", ["def"])
    refused = _score_refusal(
        "No information is available in the provided context.",
        {
            "refuse_markers": ["no information"],
            "bad_markers": ["zorath"],
        },
    )
    assert refused["ok"] is True
