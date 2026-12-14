import json
import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from ai_engine.qwen_lora import evaluation_v2 as ev
from backend import evaluation_api
from backend.ai_api import router as ai_router


def adapter(path: Path):
    path.mkdir()
    (path / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 1,
        "target_modules": ["q_proj"], "base_model_name_or_path": ev.MODEL_ID,
    }))
    header = json.dumps({
        "q_proj.lora_A.weight": {"dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]},
        "q_proj.lora_B.weight": {"dtype": "F32", "shape": [1, 1], "data_offsets": [4, 8]},
    }).encode()
    (path / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 8)
    return path


@pytest.fixture
def inputs(tmp_path):
    dataset = tmp_path / "test.jsonl"
    rows = [{"instruction": f"Question {i}", "response": "4", "language": ["en", "uk", "ru"][i % 3]} for i in range(801)]
    dataset.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return dataset, {"LoRA v1": adapter(tmp_path / "v1"), "LoRA v2": adapter(tmp_path / "v2")}


class FakeRunner:
    instances = []

    def __init__(self, adapter, max_new_tokens, seed):
        self.closed = False
        self.calls = 0
        self.__class__.instances.append(self)

    def sample(self, row, score_loss=True):
        self.calls += 1
        return {"answer": row.get("response", row.get("markers", [""])[0]),
                "latency_seconds": .5, "generated_tokens": 2, "nll_sum": 2 * math.log(2),
                "reference_tokens": 2, "correct_tokens": 1}

    def close(self):
        self.closed = True


def test_full_comparison_uses_801_rows_and_preserves_inputs(inputs, tmp_path):
    dataset, adapters = inputs
    tracked = [dataset, *[file for path in adapters.values() for file in path.iterdir()]]
    before = {file: (file.read_bytes(), file.stat().st_mtime_ns) for file in tracked}
    FakeRunner.instances = []
    report = ev.evaluate(dataset, adapters, tmp_path / "reports", runner_factory=FakeRunner)
    assert report["status"] == "completed"
    assert report["generation"]["do_sample"] is False
    assert [m["name"] for m in report["models"]] == ["Qwen Base", "LoRA v1", "LoRA v2"]
    assert all(r.closed and r.calls == 801 + 9 + 3 for r in FakeRunner.instances)
    for model in report["models"]:
        assert model["metrics"]["accuracy"] == 1
        assert model["metrics"]["token_accuracy"] == .5
        assert model["metrics"]["perplexity"] == pytest.approx(2)
        assert model["metrics"]["tokens_per_second"] == 4
        assert set(model["languages"]) == {"en", "uk", "ru"}
        assert model["hallucination"]["heuristic_rate"] == 0
    assert json.loads((tmp_path / "reports" / f"{report['id']}.json").read_text(encoding="utf-8"))["status"] == "completed"
    assert before == {file: (file.read_bytes(), file.stat().st_mtime_ns) for file in tracked}


def test_weighted_loss_and_overflow():
    rows = [dict(reference_tokens=1, nll_sum=1, correct_tokens=1, latency_seconds=1, generated_tokens=2, exact_match=True),
            dict(reference_tokens=3, nll_sum=9, correct_tokens=0, latency_seconds=3, generated_tokens=6, exact_match=False)]
    result = ev.summarize(rows)
    assert result["loss"] == 2.5
    assert result["token_accuracy"] == .25
    assert result["latency_p95_seconds"] == 3
    assert result["tokens_per_second"] == 2
    rows[0]["nll_sum"] = 4000
    assert ev.summarize(rows)["perplexity"] is None
    assert ev.summarize(rows)["perplexity_overflow"]


def test_duplicates_and_split_leakage(tmp_path):
    rows = [dict(instruction="Task Case 1.", response="a", language="en"),
            dict(instruction=" task case 1. ", response="A", language="en"),
            dict(instruction="Task Case 2.", response="a", language="en")]
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    (tmp_path / "train.jsonl").write_text(json.dumps(rows[0]))
    _, result = ev.inspect_dataset(path, expected=3)
    assert result["duplicate_prompt_rows"] == 1
    assert result["duplicate_pair_rows"] == 1
    assert result["duplicate_template_rows"] == 2
    assert result["overlap"]["train"]["prompt_overlap_rows"] == 2
    assert result["overlap"]["train"]["template_overlap_rows"] == 3
    assert not result["overlap"]["validation"]["available"]
    with pytest.raises(ValueError, match="Expected 801"):
        ev.inspect_dataset(path)


def test_bad_checkpoints_block_model_loading(inputs, tmp_path):
    dataset, adapters = inputs
    (adapters["LoRA v2"] / "adapter_model.safetensors").write_bytes(b"broken")
    factory = Mock()
    with pytest.raises(ValueError, match="Checkpoint validation failed"):
        ev.evaluate(dataset, adapters, tmp_path / "reports", runner_factory=factory)
    factory.assert_not_called()
    assert not ev.validate_checkpoint(adapters["LoRA v2"])["valid"]


def test_wrong_base_rejected(tmp_path):
    path = adapter(tmp_path / "adapter")
    config = path / "adapter_config.json"
    value = json.loads(config.read_text())
    value["base_model_name_or_path"] = "wrong/model"
    config.write_text(json.dumps(value))
    assert not ev.validate_checkpoint(path)["valid"]


def test_failure_saved_and_model_released(inputs, tmp_path):
    class BrokenRunner(FakeRunner):
        def sample(self, *args, **kwargs):
            raise RuntimeError("mock generation failure")
    dataset, adapters = inputs
    with pytest.raises(RuntimeError, match="mock generation failure"):
        ev.evaluate(dataset, adapters, tmp_path / "reports", runner_factory=BrokenRunner)
    report = json.loads(next((tmp_path / "reports").glob("*.json")).read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert BrokenRunner.instances[-1].closed


def test_read_only_endpoints_and_corrupt_report(tmp_path, monkeypatch):
    app = FastAPI()
    app.state.evaluation_reports_dir = tmp_path
    app.include_router(evaluation_api.router)
    monkeypatch.setattr(evaluation_api, "preflight", lambda: {"ready": False})
    report_id = "20261214T123456123456Z_1234abcd"
    (tmp_path / f"{report_id}.json").write_text(json.dumps({"created_at": "2026-12-14", "status": "completed", "models": []}))
    client = TestClient(app)
    assert client.get("/api/evaluations/status").json()["inference_enabled"] is False
    assert client.get("/api/evaluations/validation").json() == {"ready": False}
    assert len(client.get("/api/evaluations/reports").json()["reports"]) == 1
    assert client.get(f"/api/evaluations/reports/{report_id}").status_code == 200
    assert client.get("/api/evaluations/reports/bad-id").status_code == 422
    assert client.post("/api/evaluations/runs").status_code == 409
    (tmp_path / f"{report_id}.json").write_text("broken")
    assert client.get("/api/evaluations/reports").json()["unreadable"] == [report_id]
    assert client.get(f"/api/evaluations/reports/{report_id}").status_code == 422


def test_unexpected_stream_failure_is_an_sse_error():
    app = FastAPI()
    app.include_router(ai_router)
    gateway = Mock()
    def failed_stream(*args):
        yield {"type": "text", "text": "partial"}
        raise RuntimeError("private internals")
    gateway.stream = failed_stream
    app.state.provider_gateway = gateway
    response = TestClient(app).post("/api/ai/stream", json={"provider": "local", "model": "qwen", "prompt": "hi"})
    assert 'event: error' in response.text
    assert '"status":500' in response.text
    assert "private internals" not in response.text
    assert "event: done" not in response.text


def test_cli_run_requires_training_confirmation(monkeypatch):
    monkeypatch.setattr("sys.argv", ["evaluation_v2", "--run"])
    with pytest.raises(SystemExit) as error:
        ev.main()
    assert error.value.code == 2


def test_cpu_runner_greedy_generation_and_prompt_masking(monkeypatch):
    import torch

    class Tokens(dict):
        @property
        def input_ids(self):
            return self["input_ids"]

    class Tokenizer:
        eos_token_id = 0
        def apply_chat_template(self, messages, **kwargs):
            assert messages[0]["content"] == ev.SYSTEM
            return "prompt"
        def __call__(self, text, **kwargs):
            if text == "prompt":
                return Tokens(input_ids=torch.tensor([[1, 2]]), attention_mask=torch.tensor([[1, 1]]))
            return Tokens(input_ids=[3, 4])
        def decode(self, tokens, **kwargs):
            assert tokens == [3, 4, 0]
            return "answer"

    class Model:
        config = SimpleNamespace(max_position_embeddings=100)
        def generate(self, **kwargs):
            assert kwargs["do_sample"] is False
            assert kwargs["num_beams"] == 1
            assert kwargs["input_ids"].device.type == "cpu"
            assert torch.is_inference_mode_enabled()
            return torch.tensor([[1, 2, 3, 4, 0]])
        def __call__(self, **kwargs):
            assert kwargs["labels"].tolist() == [[-100, -100, 3, 4]]
            logits = torch.zeros((1, 4, 5))
            logits[0, 1, 3] = 1
            logits[0, 2, 4] = 1
            return SimpleNamespace(loss=torch.tensor(.5), logits=logits)
        def eval(self):
            return self

    loader = Mock(return_value=Model())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=Tokenizer())),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=loader)))
    # Avoid changing test-process-wide settings while exercising constructor flags.
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    monkeypatch.setattr(torch, "manual_seed", Mock())
    monkeypatch.setattr(torch, "use_deterministic_algorithms", Mock())
    runner = ev.CpuRunner(None, 8, 42)
    assert loader.call_args.kwargs["local_files_only"] is True
    assert loader.call_args.kwargs["device_map"] == {"": "cpu"}
    result = runner.sample({"instruction": "question", "response": "answer"})
    assert result["reference_tokens"] == 2
    assert result["nll_sum"] == 1
    assert result["correct_tokens"] == 2
    assert result["generated_tokens"] == 3
    runner.close()
