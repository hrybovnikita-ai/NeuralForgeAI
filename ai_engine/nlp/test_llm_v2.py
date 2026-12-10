from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from ai_engine.nlp import llm_v2_training as training


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear(inputs)


def create_base_checkpoint() -> tuple[dict, TinyModel, torch.optim.Optimizer, torch.Generator]:
    config = {"vocab_size": 2}
    fingerprints = {
        "llm_v2_tokenizer.json": "tokenizer-hash",
        "v2_train.txt": "training-hash",
        "v2_validation.txt": "validation-hash",
    }
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00003)
    optimizer.zero_grad(set_to_none=True)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    generator = torch.Generator().manual_seed(1234)
    checkpoint = training._make_checkpoint(
        step=training.BASE_STEPS,
        config=config,
        settings={
            "steps": training.BASE_STEPS,
            "batch_size": 4,
            "seq_len": 64,
        },
        fingerprints=fingerprints,
        model=model,
        optimizer=optimizer,
        generator=generator,
        best_loss=2.5,
        patience_counter=training.EARLY_STOPPING_PATIENCE,
    )
    return checkpoint, model, optimizer, generator


def assert_optimizer_state_equal(actual: dict, expected: dict) -> None:
    assert actual["param_groups"] == expected["param_groups"]
    assert actual["state"].keys() == expected["state"].keys()
    for parameter_id, expected_state in expected["state"].items():
        for key, expected_value in expected_state.items():
            actual_value = actual["state"][parameter_id][key]
            if isinstance(expected_value, torch.Tensor):
                assert torch.equal(actual_value, expected_value)
            else:
                assert actual_value == expected_value


def test_extension_schedule_warms_up_then_decays() -> None:
    start = training.BASE_STEPS
    warmup_end = start + training.EXTENSION_WARMUP_STEPS

    assert training.extension_learning_rate(start) == pytest.approx(
        training.EXTENSION_START_LR
    )
    assert training.extension_learning_rate(warmup_end) == pytest.approx(
        training.EXTENSION_MAX_LR
    )
    assert training.extension_learning_rate(warmup_end + 1) < training.EXTENSION_MAX_LR
    assert training.extension_learning_rate(training.EXTENSION_STEPS) == pytest.approx(
        training.EXTENSION_MIN_LR
    )


def test_start_extension_preserves_state_backs_up_files_and_resets_patience(
    tmp_path: Path,
) -> None:
    base_checkpoint, _, _, _ = create_base_checkpoint()
    config = base_checkpoint["config"]
    fingerprints = base_checkpoint["fingerprints"]
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    best_path = model_dir / "llm_v2_model.pt"
    last_path = model_dir / "llm_v2_last.pt"
    tokenizer_path = model_dir / "llm_v2_tokenizer.json"
    torch.save(base_checkpoint, best_path)
    torch.save(base_checkpoint, last_path)
    tokenizer_path.write_text("tokenizer fixture", encoding="utf-8")
    original_files = {
        path.name: path.read_bytes()
        for path in (best_path, last_path, tokenizer_path)
    }

    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.3)
    generator = torch.Generator().manual_seed(9)

    step, best_loss, patience, settings, backup_dir = training.start_extension(
        base_checkpoint,
        config,
        fingerprints,
        model,
        optimizer,
        generator,
        best_path,
        last_path,
        tokenizer_path,
        model_dir,
    )

    assert step == training.BASE_STEPS
    assert best_loss == base_checkpoint["best_loss"]
    assert patience == 0
    assert settings["steps"] == training.EXTENSION_STEPS
    assert settings["lr_schedule"] == training.EXTENSION_SCHEDULE
    for key, value in base_checkpoint["model_state_dict"].items():
        assert torch.equal(model.state_dict()[key], value)
    assert_optimizer_state_equal(
        optimizer.state_dict(), base_checkpoint["optimizer_state_dict"]
    )
    assert torch.equal(generator.get_state(), base_checkpoint["generator_state"])
    assert best_path.read_bytes() == original_files[best_path.name]
    for name, contents in original_files.items():
        assert (backup_dir / name).read_bytes() == contents

    extension_checkpoint = training.load_checkpoint(last_path)
    assert extension_checkpoint["training_mode"] == "extension"
    assert extension_checkpoint["step"] == training.BASE_STEPS
    assert extension_checkpoint["patience"] == 0


def test_resume_extension_restores_optimizer_rng_and_patience() -> None:
    base_checkpoint, _, _, _ = create_base_checkpoint()
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.3)
    generator = torch.Generator().manual_seed(9)
    extension_settings = training._extension_settings(4, 64)
    checkpoint = training._make_checkpoint(
        step=731,
        config=base_checkpoint["config"],
        settings=extension_settings,
        fingerprints=base_checkpoint["fingerprints"],
        model=base_checkpoint_model(base_checkpoint),
        optimizer=base_checkpoint_optimizer(base_checkpoint),
        generator=torch.Generator().manual_seed(456),
        best_loss=1.75,
        patience_counter=2,
        training_mode="extension",
    )

    step, best_loss, patience, settings = training.resume_extension(
        checkpoint,
        base_checkpoint["config"],
        base_checkpoint["fingerprints"],
        model,
        optimizer,
        generator,
    )

    assert step == 731
    assert best_loss == 1.75
    assert patience == 2
    assert settings == extension_settings
    assert_optimizer_state_equal(
        optimizer.state_dict(), checkpoint["optimizer_state_dict"]
    )
    expected_generator = torch.Generator()
    expected_generator.set_state(checkpoint["generator_state"])
    assert torch.equal(
        torch.randint(0, 1000, (8,), generator=generator),
        torch.randint(0, 1000, (8,), generator=expected_generator),
    )

    changed_fingerprints = dict(base_checkpoint["fingerprints"])
    changed_fingerprints["v2_train.txt"] = "changed"
    changed_model = TinyModel()
    with pytest.raises(ValueError, match="tokenizer, or dataset changed"):
        training.resume_extension(
            checkpoint,
            base_checkpoint["config"],
            changed_fingerprints,
            changed_model,
            torch.optim.AdamW(changed_model.parameters()),
            torch.Generator(),
        )


def base_checkpoint_model(checkpoint: dict) -> TinyModel:
    model = TinyModel()
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def base_checkpoint_optimizer(checkpoint: dict) -> torch.optim.Optimizer:
    model = base_checkpoint_model(checkpoint)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00003)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return optimizer