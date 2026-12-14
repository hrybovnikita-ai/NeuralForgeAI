
"""
NeuralForge AI — Training Monitor tests.

CPU-only tests.
No real training or GPU allocation.
"""

import json

import pytest

from .service import TrainingMonitorService
from .process_monitor import ProcessMonitor
from .gpu_monitor import GPUMonitor
from .metrics_reader import MetricsReader
from .eta_calculator import ETACalculator


@pytest.fixture
def service(tmp_path):

    models_dir = tmp_path / "models"

    models_dir.mkdir()

    return TrainingMonitorService(models_dir)


@pytest.fixture
def mocked_service(service, monkeypatch):

    monkeypatch.setattr(
        service.process_monitor,
        "summary",
        lambda: {
            "status": "online",
            "processes": [],
        },
    )

    monkeypatch.setattr(
        service.gpu_monitor,
        "summary",
        lambda: {
            "status": "online",
            "gpu_count": 1,
            "gpus": [
                {
                    "name": "Test GPU",
                    "temperature_c": 45,
                    "memory_total_mb": 8192,
                    "memory_used_mb": 4096,
                },
            ],
        },
    )

    monkeypatch.setattr(
        service.metrics_reader,
        "read_model",
        lambda model_name: {
            "status": "online",
            "model_name": model_name,
            "global_step": 800,
            "max_steps": 1200,
            "progress": 66.67,
        },
    )

    monkeypatch.setattr(
        service.metrics_reader,
        "summary",
        lambda: {
            "status": "online",
            "models": [],
        },
    )

    monkeypatch.setattr(
        service.eta_calculator,
        "calculate",
        lambda model_name: {
            "status": "online",
            "model_name": model_name,
            "remaining_steps": 400,
            "estimated_remaining_seconds": 2400,
        },
    )

    return service


# ==========================
# SERVICE INITIALIZATION
# ==========================


def test_service_initialization(service):

    assert service.VERSION == "1.0.0"


def test_process_monitor_initialized(service):

    assert isinstance(
        service.process_monitor,
        ProcessMonitor,
    )


def test_gpu_monitor_initialized(service):

    assert isinstance(
        service.gpu_monitor,
        GPUMonitor,
    )


def test_metrics_reader_initialized(service):

    assert isinstance(
        service.metrics_reader,
        MetricsReader,
    )


def test_eta_calculator_initialized(service):

    assert isinstance(
        service.eta_calculator,
        ETACalculator,
    )


# ==========================
# HEALTH
# ==========================


def test_health_status(service):

    result = service.health()

    assert result["status"] == "online"


def test_health_version(service):

    assert service.health()["version"] == "1.0.0"


def test_health_read_only(service):

    assert service.health()["mode"] == "read_only"


def test_health_capabilities(service):

    capabilities = service.health()["capabilities"]

    assert capabilities["process_monitoring"] is True

    assert capabilities["gpu_monitoring"] is True

    assert capabilities["checkpoint_metrics"] is True

    assert capabilities["eta_estimation"] is True


def test_health_safety(service):

    capabilities = service.health()["capabilities"]

    assert capabilities["automatic_training"] is False

    assert capabilities["process_termination"] is False

    assert capabilities["automatic_recovery"] is False

    assert capabilities["live_step_tracking"] is False


# ==========================
# SAFE CALL
# ==========================


def test_safe_call_success(service):

    result = service.safe_call(
        lambda: {"status": "online"},
    )

    assert result["status"] == "online"


def test_safe_call_arguments(service):

    result = service.safe_call(
        lambda value: {"value": value},
        123,
    )

    assert result["value"] == 123


def test_safe_call_exception(service):

    def failing_function():

        raise RuntimeError("Test failure")

    result = service.safe_call(failing_function)

    assert result["status"] == "error"

    assert result["error"] == "Test failure"

    assert result["error_type"] == "RuntimeError"


# ==========================
# PROCESS MONITOR
# ==========================


def test_process_summary(mocked_service):

    result = mocked_service.get_processes()

    assert result["status"] == "online"

    assert result["processes"] == []


# ==========================
# GPU MONITOR
# ==========================


def test_gpu_summary(mocked_service):

    result = mocked_service.get_gpu()

    assert result["status"] == "online"

    assert result["gpu_count"] == 1


def test_gpu_temperature(mocked_service):

    result = mocked_service.get_gpu()

    assert result["gpus"][0]["temperature_c"] == 45


# ==========================
# MODEL METRICS
# ==========================


def test_model_metrics(mocked_service):

    result = mocked_service.get_metrics("test_model")

    assert result["model_name"] == "test_model"

    assert result["global_step"] == 800

    assert result["max_steps"] == 1200


def test_model_progress(mocked_service):

    result = mocked_service.get_metrics("test_model")

    assert result["progress"] == 66.67


def test_model_list(mocked_service):

    result = mocked_service.get_models()

    assert result["status"] == "online"

    assert result["models"] == []


# ==========================
# ETA
# ==========================


def test_eta_result(mocked_service):

    result = mocked_service.get_eta("test_model")

    assert result["remaining_steps"] == 400

    assert result["estimated_remaining_seconds"] == 2400


# ==========================
# MODEL SUMMARY
# ==========================


def test_model_summary(mocked_service):

    result = mocked_service.get_model("test_model")

    assert result["status"] == "online"

    assert result["model_name"] == "test_model"

    assert result["failed_components"] == []

    assert "metrics" in result

    assert "eta" in result


def test_model_metrics_failure(
    mocked_service,
    monkeypatch,
):

    def fail(model_name):
        raise RuntimeError("Metrics unavailable")

    monkeypatch.setattr(
        mocked_service.metrics_reader,
        "read_model",
        fail,
    )

    result = mocked_service.get_model("test_model")

    assert result["status"] == "degraded"

    assert "metrics" in result["failed_components"]

    assert result["eta"]["status"] == "online"


def test_model_eta_failure(
    mocked_service,
    monkeypatch,
):

    def fail(model_name):
        raise RuntimeError("ETA unavailable")

    monkeypatch.setattr(
        mocked_service.eta_calculator,
        "calculate",
        fail,
    )

    result = mocked_service.get_model("test_model")

    assert result["status"] == "degraded"

    assert "eta" in result["failed_components"]

    assert result["metrics"]["status"] == "online"


# ==========================
# FULL SUMMARY
# ==========================


def test_full_summary(mocked_service):
    result = mocked_service.summary("test_model")

    assert result["status"] == "online"
    assert result["selected_model"] == "test_model"
    assert result["failed_components"] == []
    assert "processes" in result
    assert "gpu" in result
    assert "model" in result


def test_summary_safety(mocked_service):
    result = mocked_service.summary("test_model")
    safety = result["safety"]
    assert safety["read_only"] is True
    assert safety["training_started"] is False
    assert safety["processes_modified"] is False
    assert safety["model_weights_loaded"] is False


def test_summary_gpu_failure(
    mocked_service,
    monkeypatch,
):

    def fail():
        raise RuntimeError("GPU unavailable")

    monkeypatch.setattr(
        mocked_service.gpu_monitor,
        "summary",
        fail,
    )

    result = mocked_service.summary("test_model")
    assert result["status"] == "degraded"
    assert "gpu" in result["failed_components"]
    assert result["model"]["status"] == "online"


def test_summary_process_failure(
    mocked_service,
    monkeypatch,
):

    def fail():
        raise RuntimeError("Process scan failed")

    monkeypatch.setattr(
        mocked_service.process_monitor,
        "summary",
        fail,
    )

    result = mocked_service.summary("test_model")

    assert result["status"] == "degraded"
    assert "processes" in result["failed_components"]
    assert result["gpu"]["status"] == "online"


def test_summary_model_failure(
    mocked_service,
    monkeypatch,
):

    def fail(model_name):
        raise RuntimeError("Checkpoint unavailable")

    monkeypatch.setattr(
        mocked_service.metrics_reader,
        "read_model",
        fail,
    )

    result = mocked_service.summary("test_model")
    assert result["status"] == "degraded"
    assert "model" in result["failed_components"]


def test_summary_json_serializable(mocked_service):
    result = mocked_service.summary("test_model")
    serialized = json.dumps(
        result,
        allow_nan=False,
    )

    restored = json.loads(serialized)
    assert restored["status"] == "online"


def test_summary_timestamp(mocked_service):
    result = mocked_service.summary("test_model")
    assert result["checked_at"].endswith("+00:00")
