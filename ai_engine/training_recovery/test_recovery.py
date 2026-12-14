from __future__ import annotations
import json
from pathlib import Path
import pytest
import torch

from safetensors.torch import save_file

from .checkpoint_manager import CheckpointManager
from .validator import CheckpointValidator
from .recovery import TrainingRecovery
from .session_manager import SessionManager

@pytest.fixture(autouse=True)
def mock_gpu_python(monkeypatch):
    from . import recovery as recovery_module

    monkeypatch.setattr(
        recovery_module,
        "get_gpu_python",
        lambda: "mock-gpu-python",
    )


@pytest.fixture
def manager(tmp_path):
    return CheckpointManager(tmp_path / "models")


@pytest.fixture
def sessions(tmp_path):
    return SessionManager(tmp_path / "sessions.sqlite3")


def create_lora_checkpoint(
    root: Path,
    step: int = 200,
    complete: bool = True,
):
    path = (
        root
        / "qwen25_1_5b_lora_v2"
        / f"checkpoint-{step}"
    )

    path.mkdir(parents=True, exist_ok=True)

    state = {
        "global_step": step,
        "max_steps": 1200,
        "epoch": 0.5,
        "best_metric": 0.19,
    }

    config = {
        "peft_type": "LORA",
        "base_model_name_or_path":
            "Qwen/Qwen2.5-1.5B-Instruct",
        "r": 16,
        "lora_alpha": 32,
    }

    (path / "trainer_state.json").write_text(
        json.dumps(state),
        encoding="utf-8",
    )

    (path / "adapter_config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    if complete:
        save_file(
            {
                "layer.lora_A.weight": torch.ones(2, 2),
                "layer.lora_B.weight": torch.ones(2, 2),
            },
            str(path / "adapter_model.safetensors"),
        )

        for name in (
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
        ):
            torch.save(
                {"test": torch.tensor([1])},
                path / name,
            )

    return path


# ==========================================
# CHECKPOINT MANAGER TESTS
# ==========================================


def test_empty_checkpoint_directory(manager):
    assert manager.discover() == []


def test_discover_checkpoint(manager):
    create_lora_checkpoint(manager.models_dir)

    checkpoints = manager.discover()

    assert len(checkpoints) == 1
    assert checkpoints[0].step == 200
    assert checkpoints[0].complete is True


def test_latest_checkpoint(manager):
    create_lora_checkpoint(manager.models_dir, 100)
    create_lora_checkpoint(manager.models_dir, 200)
    create_lora_checkpoint(manager.models_dir, 300)

    latest = manager.latest_checkpoint(
        "qwen25_1_5b_lora_v2"
    )

    assert latest is not None
    assert latest.step == 300


def test_incomplete_checkpoint(manager):
    create_lora_checkpoint(
        manager.models_dir,
        complete=False,
    )

    checkpoints = manager.discover()

    assert len(checkpoints) == 1
    assert checkpoints[0].complete is False


def test_skip_incomplete_latest(manager):
    create_lora_checkpoint(manager.models_dir, 100)

    create_lora_checkpoint(
        manager.models_dir,
        200,
        complete=False,
    )

    latest = manager.latest_checkpoint(
        "qwen25_1_5b_lora_v2"
    )

    assert latest.step == 100


def test_checkpoint_summary(manager):
    create_lora_checkpoint(manager.models_dir, 100)
    create_lora_checkpoint(manager.models_dir, 200)

    summary = manager.summary()

    assert summary["total_checkpoints"] == 2
    assert summary["structurally_complete"] == 2


# ==========================================
# CHECKPOINT VALIDATOR TESTS
# ==========================================


def test_validate_lora(manager):
    path = create_lora_checkpoint(
        manager.models_dir
    )

    result = CheckpointValidator().validate(path)

    assert result.valid is True
    assert result.step == 200
    assert result.metadata["tensor_count"] == 2


def test_validate_missing_checkpoint(tmp_path):
    result = CheckpointValidator().validate(
        tmp_path / "missing.pt"
    )

    assert result.valid is False
    assert result.errors


def test_validate_corrupted_weights(manager):
    path = create_lora_checkpoint(
        manager.models_dir
    )

    (path / "adapter_model.safetensors").write_bytes(
        b"invalid weights"
    )

    result = CheckpointValidator().validate(path)

    assert result.valid is False


def test_validate_pytorch(tmp_path):
    path = tmp_path / "interrupt.pt"

    torch.save(
        {
            "step": 1022,
            "model_state": {
                "weight": torch.ones(2, 2)
            },
            "optimizer_state": {},
        },
        path,
    )

    result = CheckpointValidator().validate(path)

    assert result.valid is True
    assert result.step == 1022
    assert result.metadata["tensor_count"] == 1


def test_checksum(tmp_path):
    path = tmp_path / "test.bin"
    path.write_bytes(b"NeuralForge AI")

    validator = CheckpointValidator()

    first = validator.calculate_checksum(path)
    second = validator.calculate_checksum(path)

    assert first == second
    assert len(first) == 64


# ==========================================
# RECOVERY ENGINE TESTS
# ==========================================


def test_qwen_recovery_plan(manager):
    create_lora_checkpoint(
        manager.models_dir,
        step=300,
    )

    recovery = TrainingRecovery()
    recovery.manager = manager

    plan = recovery.prepare_qwen(
        target_steps=1200
    )

    assert plan.current_step == 300
    assert plan.remaining_steps == 900
    assert plan.progress == 25.0
    assert "--resume" in plan.command
    assert "--device" in plan.command


def test_recovery_missing_checkpoint(manager):
    recovery = TrainingRecovery()
    recovery.manager = manager

    with pytest.raises(FileNotFoundError):
        recovery.prepare_qwen()


def test_recovery_invalid_target(manager):
    create_lora_checkpoint(manager.models_dir)

    recovery = TrainingRecovery()
    recovery.manager = manager

    with pytest.raises(ValueError):
        recovery.prepare_qwen(
            target_steps=100
        )


def test_llm_recovery_plan(tmp_path, monkeypatch):
    from . import recovery as recovery_module

    monkeypatch.setattr(
        recovery_module,
        "ROOT",
        tmp_path,
    )

    path = (
        tmp_path
        / "models"
        / "llm_v3"
        / "interrupt.pt"
    )

    path.parent.mkdir(parents=True)

    torch.save(
        {
            "step": 1022,
            "model_state": {
                "weight": torch.ones(2, 2)
            },
        },
        path,
    )

    plan = TrainingRecovery().prepare_llm(
        target_steps=2000
    )

    assert plan.current_step == 1022
    assert plan.remaining_steps == 978
    assert plan.progress == 51.1
    assert "--extend-steps" in plan.command


# ==========================================
# SESSION MANAGER TESTS
# ==========================================


def test_empty_sessions(sessions):
    assert sessions.history() == []
    assert sessions.active_session() is None


def test_start_session(sessions):
    session_id = sessions.start_session(
        model_name="qwen",
        target_steps=1200,
        current_step=300,
    )

    session = sessions.get_session(session_id)

    assert session["status"] == "running"
    assert session["progress"] == 25.0


def test_update_progress(sessions):
    session_id = sessions.start_session(
        "qwen",
        target_steps=1200,
    )

    sessions.update_progress(
        session_id,
        600,
    )

    session = sessions.get_session(session_id)

    assert session["current_step"] == 600
    assert session["progress"] == 50.0


def test_parallel_training_blocked(sessions):
    sessions.start_session(
        "qwen",
        target_steps=1200,
    )

    with pytest.raises(RuntimeError):
        sessions.start_session(
            "llm_v3",
            target_steps=2000,
        )


def test_complete_session(sessions):
    session_id = sessions.start_session(
        "qwen",
        target_steps=100,
    )

    sessions.update_progress(session_id, 100)
    sessions.finish_session(session_id)

    session = sessions.get_session(session_id)

    assert session["status"] == "completed"
    assert session["progress"] == 100.0
    assert sessions.active_session() is None


def test_interrupted_session(sessions):
    session_id = sessions.start_session(
        "qwen",
        target_steps=1200,
        current_step=300,
    )

    sessions.finish_session(
        session_id,
        status="interrupted",
    )

    session = sessions.get_session(session_id)

    assert session["status"] == "interrupted"
    assert session["remaining_steps"] == 900


def test_failed_session(sessions):
    session_id = sessions.start_session(
        "qwen",
        target_steps=1200,
    )

    sessions.finish_session(
        session_id,
        status="failed",
        error="Training error",
    )

    session = sessions.get_session(session_id)

    assert session["status"] == "failed"
    assert session["error"] == "Training error"


def test_session_persistence(tmp_path):
    database = tmp_path / "sessions.sqlite3"

    first = SessionManager(database)

    session_id = first.start_session(
        "qwen",
        target_steps=1200,
        current_step=300,
    )

    second = SessionManager(database)

    session = second.get_session(session_id)

    assert session["current_step"] == 300
    assert session["status"] == "running"


def test_invalid_progress(sessions):
    session_id = sessions.start_session(
        "qwen",
        target_steps=100,
    )

    with pytest.raises(ValueError):
        sessions.update_progress(
            session_id,
            101,
        )


def test_session_summary(sessions):
    session_id = sessions.start_session(
        "qwen",
        target_steps=100,
    )

    sessions.update_progress(session_id, 100)
    sessions.finish_session(session_id)

    summary = sessions.summary()

    assert summary["total_sessions"] == 1
    assert summary["completed"] == 1
    assert summary["running"] == 0


def test_new_session_after_interruption(sessions):
    first = sessions.start_session(
        "qwen",
        target_steps=1200,
    )

    sessions.finish_session(
        first,
        status="interrupted",
    )

    second = sessions.start_session(
        "llm_v3",
        target_steps=2000,
    )

    assert first != second
    assert sessions.active_session()["id"] == second


def test_premature_completion(sessions):
    session_id = sessions.start_session(
        "qwen",
        target_steps=1200,
        current_step=300,
    )

    with pytest.raises(ValueError):
        sessions.finish_session(session_id)

    assert sessions.active_session() is not None
