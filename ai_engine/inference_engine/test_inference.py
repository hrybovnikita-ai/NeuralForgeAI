"""Unit tests for NeuralForge AI Inference Engine."""

import json
import pytest

from ai_engine.inference_engine.config import (
    InferenceConfig,
    GenerationConfig,
)
from ai_engine.inference_engine.runtime import InferenceRuntime
from ai_engine.inference_engine.streaming import StreamingEngine
from ai_engine.inference_engine.kv_cache import (
    KVCacheConfig,
    KVCacheManager,
)
from ai_engine.inference_engine.gpu_manager import GPUMemoryManager
from ai_engine.inference_engine.benchmark import InferenceBenchmark
from ai_engine.inference_engine.service import InferenceService


class FakeModel:
    def generate(self, prompt, **kwargs):
        return "Hello NeuralForge AI"

    def stream(self, prompt, **kwargs):
        yield "Hello"
        yield "Hello NeuralForge"
        yield "Hello NeuralForge AI"


class FakeLoader:
    def __init__(self):
        self.loaded_model_id = None
        self.model = FakeModel()

    def get_spec(self, model_id):
        if model_id != "qwen-base":
            raise ValueError("Unknown model")
        return {"model_id": model_id}

    def load(self, model_id):
        self.get_spec(model_id)
        self.loaded_model_id = model_id
        return self.model

    def unload(self):
        self.loaded_model_id = None


@pytest.fixture
def runtime():
    return InferenceRuntime(
        config=InferenceConfig(),
        loader=FakeLoader(),
    )


@pytest.fixture
def streaming(runtime):
    return StreamingEngine(runtime)


@pytest.fixture
def gpu_manager(monkeypatch):
    manager = GPUMemoryManager(reserve_mb=1024)
    monkeypatch.setattr(
        manager,
        "get_gpu_status",
        lambda: {
            "status": "online",
            "gpus": [{
                "index": 0,
                "name": "Test GPU",
                "memory_free_mb": 7000,
            }],
        },
    )

    monkeypatch.setattr(
        manager,
        "get_training_status",
        lambda: {
            "status": "online",
            "training_detected": False,
            "active_training_processes": 0,
        },
    )

    return manager


# =========================
# CONFIGURATION
# =========================

def test_inference_config():
    config = InferenceConfig()
    assert config.default_model == "qwen-base"
    assert config.max_loaded_models == 1


def test_generation_config():
    config = GenerationConfig()
    assert config.to_dict()["max_new_tokens"] > 0


def test_config_serialization():
    config = InferenceConfig()
    assert isinstance(json.dumps(config.to_dict()), str)


# =========================
# INFERENCE RUNTIME
# =========================

def test_runtime_initialization(runtime):
    assert runtime.status()["status"] == "online"


def test_runtime_initial_statistics(runtime):
    assert runtime.total_requests == 0
    assert runtime.completed_requests == 0
    assert runtime.failed_requests == 0


def test_prompt_validation(runtime):
    assert runtime.validate_prompt("  Hello  ") == "Hello"


@pytest.mark.parametrize("prompt", ["", " ", "\n"])
def test_empty_prompt(runtime, prompt):
    with pytest.raises(ValueError):
        runtime.validate_prompt(prompt)


def test_invalid_prompt_type(runtime):
    with pytest.raises(TypeError):
        runtime.validate_prompt(123)


def test_prompt_too_long(runtime):
    with pytest.raises(ValueError):
        runtime.validate_prompt(
            "a" * (runtime.config.max_prompt_chars + 1)
        )


def test_generate(runtime):
    result = runtime.generate("Hello")
    assert result.response == "Hello NeuralForge AI"
    assert result.status == "completed"


def test_generate_statistics(runtime):
    runtime.generate("Hello")
    assert runtime.total_requests == 1
    assert runtime.completed_requests == 1
    assert runtime.active_requests == 0


def test_generation_result(runtime):
    result = runtime.generate("Hello").to_dict()
    assert result["model_id"] == "qwen-base"
    assert result["output_characters"] == 20
    assert result["elapsed_seconds"] >= 0


def test_unknown_model(runtime):
    with pytest.raises(ValueError):
        runtime.generate("Hello", "unknown-model")


def test_generation_failure(runtime, monkeypatch):

    def fail(*args, **kwargs):
        raise RuntimeError("Test generation failure")

    monkeypatch.setattr(
        runtime.loader.model,
        "generate",
        fail,
    )

    with pytest.raises(RuntimeError):
        runtime.generate("Hello")

    assert runtime.failed_requests == 1
    assert runtime.active_requests == 0
    assert runtime.status()["busy"] is False


def test_unload(runtime):
    runtime.generate("Hello")
    runtime.unload()
    assert runtime.loader.loaded_model_id is None


# =========================
# STREAMING ENGINE
# =========================

def test_stream_events(streaming):
    events = list(streaming.stream("Hello"))
    assert events[0]["event"] == "start"
    assert events[-1]["event"] == "complete"


def test_stream_chunks(streaming):
    events = list(streaming.stream("Hello"))
    chunks = [
        event for event in events
        if event["event"] == "chunk"
    ]
    assert len(chunks) == 3


def test_stream_response(streaming):
    events = list(streaming.stream("Hello"))
    assert events[-1]["response"] == "Hello NeuralForge AI"


def test_stream_delta(streaming):
    events = list(streaming.stream("Hello"))
    chunks = [
        event["delta"] for event in events
        if event["event"] == "chunk"
    ]
    assert "".join(chunks) == "Hello NeuralForge AI"


def test_stream_statistics(runtime, streaming):
    list(streaming.stream("Hello"))
    assert runtime.completed_requests == 1
    assert runtime.active_requests == 0


def test_stream_sse(streaming):
    events = list(streaming.stream_sse("Hello"))
    assert events[0].startswith("event: start\n")
    assert events[-1].startswith("event: complete\n")


def test_stream_cancellation(runtime, streaming):
    events = streaming.stream("Hello")
    next(events)
    events.close()

    assert runtime.active_requests == 0
    assert runtime.status()["busy"] is False


def test_stream_failure(runtime, streaming, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("Stream failed")

    monkeypatch.setattr(
        runtime.loader.model,
        "stream",
        fail,
    )

    events = list(streaming.stream("Hello"))

    assert events[-1]["event"] == "error"
    assert runtime.failed_requests == 1
    assert runtime.active_requests == 0


# =========================
# KV CACHE MANAGER
# =========================

def test_kv_cache_qwen():
    result = KVCacheManager().estimate_model("qwen-base")
    assert result["estimated_memory_mb"] == 28.0


def test_kv_cache_neuralforge():
    result = KVCacheManager().estimate_model(
        "neuralforge-v3"
    )
    assert result["estimated_memory_mb"] == 12.0


def test_kv_cache_sequence_length():
    manager = KVCacheManager()

    first = manager.estimate_model(
        "qwen-base", sequence_length=1024
    )

    second = manager.estimate_model(
        "qwen-base", sequence_length=2048
    )

    assert second["estimated_bytes"] == (
        first["estimated_bytes"] * 2
    )


def test_kv_cache_batch_size():
    result = KVCacheManager().estimate_model(
        "qwen-base", batch_size=2
    )
    assert result["estimated_memory_mb"] == 56.0


def test_kv_cache_fp32():
    result = KVCacheManager().estimate_model(
        "qwen-base", bytes_per_element=4
    )
    assert result["estimated_memory_mb"] == 56.0


def test_kv_cache_unknown_model():
    with pytest.raises(ValueError):
        KVCacheManager().estimate_model("unknown")


def test_kv_cache_invalid_config():
    with pytest.raises(ValueError):
        KVCacheConfig(
            num_layers=0,
            num_kv_heads=2,
            head_dim=128,
        )


def test_kv_cache_compare_models():
    assert len(KVCacheManager().compare_models()) == 4


# =========================
# GPU MEMORY MANAGER
# =========================

def test_gpu_available(gpu_manager):
    result = gpu_manager.check_availability(4096)
    assert result["allowed"] is True
    assert result["usable_memory_mb"] == 5976


def test_gpu_insufficient_memory(gpu_manager):
    result = gpu_manager.check_availability(8000)
    assert result["allowed"] is False
    assert "Insufficient GPU memory" in result["reasons"]


def test_gpu_active_training(gpu_manager, monkeypatch):
    monkeypatch.setattr(
        gpu_manager,
        "get_training_status",
        lambda: {
            "status": "online",
            "training_detected": True,
        },
    )

    result = gpu_manager.check_availability(4096)

    assert result["allowed"] is False
    assert result["training_detected"] is True


def test_gpu_unavailable(gpu_manager, monkeypatch):
    monkeypatch.setattr(
        gpu_manager,
        "get_gpu_status",
        lambda: {
            "status": "unavailable",
            "gpus": [],
        },
    )

    assert gpu_manager.check_availability()["allowed"] is False


def test_gpu_unknown_training_state(gpu_manager, monkeypatch):

    monkeypatch.setattr(
        gpu_manager,
        "get_training_status",
        lambda: {"status": "error"},
    )

    assert gpu_manager.check_availability()["allowed"] is False


def test_gpu_invalid_requirement(gpu_manager):
    with pytest.raises(ValueError):
        gpu_manager.check_availability(-100)


def test_benchmark(streaming):
    result = InferenceBenchmark(streaming).run(
        model_id="qwen-base",
        runs=3,
    )

    assert result["status"] == "completed"
    assert len(result["results"]) == 3
    assert result["average_characters_per_second"] > 0


def test_benchmark_latency(streaming):

    result = InferenceBenchmark(streaming).run(
        model_id="qwen-base",
        runs=1,
    )

    assert result["average_latency_seconds"] >= 0
    assert result["average_first_chunk_seconds"] is not None


@pytest.mark.parametrize("runs", [0, -1, 11])
def test_benchmark_invalid_runs(streaming, runs):

    with pytest.raises(ValueError):
        InferenceBenchmark(streaming).run(
            model_id="qwen-base",
            runs=runs,
        )



def test_service_initialization():
    service = InferenceService()
    assert service.VERSION == "2.0.0"


def test_service_health():
    service = InferenceService()
    assert service.health()["status"] == "online"


def test_service_capabilities():
    capabilities = InferenceService().health()["capabilities"]
    assert capabilities["streaming"] is True
    assert capabilities["gpu_preflight"] is True
    assert capabilities["automatic_training"] is False


def test_service_runtime():
    service = InferenceService()
    assert service.get_runtime()["loaded_model"] is None


def test_service_cache():
    service = InferenceService()
    result = service.get_cache("qwen-base")
    assert result["estimated_memory_mb"] == 28.0


def test_service_models():
    service = InferenceService()
    assert len(service.get_models()) == 4


def test_service_unload():
    service = InferenceService()
    assert service.unload()["status"] == "unloaded"
