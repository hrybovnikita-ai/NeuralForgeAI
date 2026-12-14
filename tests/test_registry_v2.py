import json
import subprocess
import zipfile

from ai_engine import llm_training_monitor as monitor
from ai_engine.registry import discover


def test_structural_checks(tmp_path):
    path = tmp_path / "llm_v3"
    path.mkdir()
    with zipfile.ZipFile(path / "best.pt", "w") as archive:
        archive.writestr("best/data.pkl", b"never deserialize")
        archive.writestr("best/data/0", b"bytes")
    assert discover(tmp_path)[0]["issue"] == "Missing tokenizer"
    (path / "tokenizer.json").write_text("{}")
    assert discover(tmp_path)[0]["model"] == "llm_v3"
    (tmp_path / "mnist_model.pt").write_bytes(b"partial")
    assert discover(tmp_path)[0]["issue"]


def test_nested_lora(tmp_path):
    folder = tmp_path / "qwen25_1_5b_lora_v2/checkpoint-10"
    folder.mkdir(parents=True)
    (folder / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": "Qwen/Qwen2.5-1.5B-Instruct", "peft_type": "LORA"
    }))
    header = json.dumps({"weight": {"data_offsets": [0, 4], "shape": [1], "dtype": "F32"}}).encode()
    file = folder / "adapter_model.safetensors"
    file.write_bytes(len(header).to_bytes(8, "little") + header + b"1234")
    assert discover(tmp_path)[0]["model"] == "qwen2.5-1.5b-lora-v2-checkpoint-10"
    file.write_bytes(file.read_bytes()[:-1])
    assert discover(tmp_path)[0]["model"] is None


def test_single_sample_and_trainer_metrics(tmp_path, monkeypatch):
    calls = []

    def sample(*args, **kwargs):
        calls.append(args)
        return "GPU A, 80, 4096, 8192, 60\nGPU B, 0, 0, 8192, 30"

    monkeypatch.setattr(subprocess, "check_output", sample)
    monkeypatch.setattr(monitor, "detect_active_training", lambda: {"active": True})
    monkeypatch.setattr(monitor, "MODELS", tmp_path)
    (tmp_path / "llm_v3").mkdir()
    folder = tmp_path / "qwen25_1_5b_lora/checkpoint-12"
    folder.mkdir(parents=True)
    (folder / "trainer_state.json").write_text(json.dumps({
        "global_step": 12, "max_steps": 24, "log_history": [{"loss": 1.4, "step": 12}]
    }))
    data = monitor.dashboard_snapshot()
    assert len(calls) == 1
    assert data["gpu"]["devices"][0]["vram_free_gb"] == 4
    assert data["runs"][1]["metrics"]["train_loss"] == 1.4
    assert data["runs"][1]["metrics"]["progress"] == 0.5
    assert not data["can_start_gpu_job"]


def test_missing_driver(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "check_output", missing)
    assert not monitor.gpu_stats()["available"]


def test_registry_endpoint_is_read_only(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from backend import llm_training_api

    monkeypatch.setattr(llm_training_api, "ROOT", tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    path = models / "mnist_model.pt"
    path.write_bytes(b"partial")
    app = FastAPI()
    app.include_router(llm_training_api.router)
    client = TestClient(app)
    response = client.get("/api/llm-training/registry")
    assert response.status_code == 200
    assert response.json()[0]["issue"]
    assert path.read_bytes() == b"partial"
    assert client.get("/api/llm-training/verify?checkpoint=../outside.pt").status_code == 400
