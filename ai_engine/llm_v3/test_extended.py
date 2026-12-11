from __future__ import annotations

import json
from pathlib import Path

import torch

from ai_engine.llm_v3.chat_template import ChatTemplateV3
from ai_engine.llm_v3.config import ModelConfig
from ai_engine.llm_v3.dataset import MODEL_DIR, ROOT, MemmapTokenDataset
from ai_engine.llm_v3.instruction_dataset import (
    InstructionDatasetV3,
    write_seed_instruction_corpus,
)
from ai_engine.llm_v3.model import NeuralForgeLLMV3
from ai_engine.llm_v3.training import load_checkpoint, save_checkpoint, set_seed
from ai_engine.llm_v3.config import TrainingConfig


def test_chat_template() -> None:
    text = ChatTemplateV3.format_training("Hi", "Hello")
    assert "<USER>Hi</USER>" in text
    assert "<ASSISTANT>Hello</ASSISTANT>" in text
    print("chat template OK")


def test_instruction_dataset() -> None:
    info = write_seed_instruction_corpus()
    ds = InstructionDatasetV3(info["train"], max_length=128)
    item = ds[0]
    assert item["input_ids"].shape[0] == 128
    assert item["labels"].shape[0] == 128
    assert (item["labels"] == -100).any()
    print("instruction dataset OK")


def test_checkpoint_roundtrip(tmp_path: Path | None = None) -> None:
    out = Path(tmp_path) if tmp_path else ROOT / "models" / "llm_v3_test_ckpt"
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "roundtrip.pt"
    set_seed(0)
    model = NeuralForgeLLMV3(ModelConfig())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    save_checkpoint(
        ckpt_path,
        model,
        opt,
        step=7,
        best_val_loss=3.14,
        train_cfg=TrainingConfig(),
        model_cfg=ModelConfig(),
        dataset_fingerprint="abc123",
    )
    model2 = NeuralForgeLLMV3(ModelConfig())
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    ckpt = load_checkpoint(
        ckpt_path,
        model2,
        opt2,
        expected_fingerprint="abc123",
        strict_fingerprint=True,
    )
    assert ckpt["step"] == 7
    assert abs(ckpt["best_val_loss"] - 3.14) < 1e-6
    # mismatch should raise
    try:
        load_checkpoint(
            ckpt_path,
            model2,
            expected_fingerprint="zzz",
            strict_fingerprint=True,
        )
        raise AssertionError("fingerprint mismatch should raise")
    except ValueError:
        pass
    print("checkpoint resume/fingerprint OK")


def test_memmap_if_present() -> None:
    mem = ROOT / "datasets" / "llm_v3" / "memmap" / "train"
    if not (mem / "tokens.bin").exists():
        print("memmap skipped (not built yet)")
        return
    ds = MemmapTokenDataset(mem, seq_len=1024)
    x, y = ds[0]
    assert x.shape == (1024,)
    assert torch.equal(x[1:], y[:-1])
    MemmapTokenDataset.validate_fingerprint(mem, ds.fingerprint)
    print("memmap dataset OK", ds.statistics())


def run_all() -> None:
    test_chat_template()
    test_instruction_dataset()
    test_checkpoint_roundtrip()
    test_memmap_if_present()
    print("\nExtended tests passed!")


if __name__ == "__main__":
    run_all()
