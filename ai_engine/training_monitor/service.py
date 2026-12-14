"""
NeuralForge AI — Training Monitor Service.

Unified read-only monitoring service.
"""

from __future__ import annotations

import argparse
import json

from pathlib import Path
from datetime import datetime, timezone

from .process_monitor import ProcessMonitor
from .gpu_monitor import GPUMonitor
from .metrics_reader import MetricsReader
from .eta_calculator import ETACalculator


ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"


class TrainingMonitorService:

    VERSION = "1.0.0"

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
    ):
        self.models_dir = Path(models_dir).resolve()

        self.process_monitor = ProcessMonitor()

        self.gpu_monitor = GPUMonitor()

        self.metrics_reader = MetricsReader(
            self.models_dir,
        )

        self.eta_calculator = ETACalculator(
            self.models_dir,
        )

    @staticmethod
    def timestamp() -> str:

        return datetime.now(
            timezone.utc,
        ).isoformat()

    @staticmethod
    def safe_call(function, *args) -> dict:

        try:

            return function(*args)

        except Exception as error:

            return {
                "status": "error",
                "error": str(error),
                "error_type": type(error).__name__,
            }

    def get_processes(self) -> dict:

        return self.safe_call(
            self.process_monitor.summary,
        )

    def get_gpu(self) -> dict:

        return self.safe_call(
            self.gpu_monitor.summary,
        )

    def get_metrics(
        self,
        model_name: str,
    ) -> dict:

        return self.safe_call(
            self.metrics_reader.read_model,
            model_name,
        )

    def get_eta(
        self,
        model_name: str,
    ) -> dict:

        return self.safe_call(
            self.eta_calculator.calculate,
            model_name,
        )

    def get_models(self) -> dict:

        return self.safe_call(
            self.metrics_reader.summary,
        )

    def get_model(
        self,
        model_name: str,
    ) -> dict:

        metrics = self.get_metrics(model_name)

        eta = self.get_eta(model_name)

        errors = [
            name
            for name, data in {
                "metrics": metrics,
                "eta": eta,
            }.items()
            if data.get("status") == "error"
        ]

        return {
            "status": "degraded" if errors else "online",
            "version": self.VERSION,
            "mode": "read_only",
            "checked_at": self.timestamp(),
            "model_name": model_name,

            "metrics": metrics,
            "eta": eta,
            "failed_components": errors,

            "warnings": [
                "Model metrics are based on saved checkpoints.",
                "ETA is an estimate, not a live prediction.",
            ],
        }

    def health(self) -> dict:

        return {
            "status": "online",
            "version": self.VERSION,
            "service": "training_monitor",
            "mode": "read_only",
            "checked_at": self.timestamp(),

            "capabilities": {
                "process_monitoring": True,
                "gpu_monitoring": True,
                "checkpoint_metrics": True,
                "eta_estimation": True,

                "live_step_tracking": False,
                "automatic_training": False,
                "process_termination": False,
                "automatic_recovery": False,
            },
        }

    def summary(
        self,
        model_name: str = "qwen25_1_5b_lora_v2",
    ) -> dict:

        processes = self.get_processes()

        gpu = self.get_gpu()

        model = self.get_model(model_name)

        components = {
            "processes": processes,
            "gpu": gpu,
            "model": model,
        }

        failed_components = [
            name
            for name, data in components.items()
            if data.get("status") in {
                "error",
                "degraded",
                "unavailable",
                "offline",
            }
        ]

        return {
            "status": (
                "degraded"
                if failed_components
                else "online"
            ),

            "version": self.VERSION,
            "service": "training_monitor",
            "mode": "read_only",
            "checked_at": self.timestamp(),

            "selected_model": model_name,

            "processes": processes,
            "gpu": gpu,
            "model": model,

            "failed_components": failed_components,

            "safety": {
                "read_only": True,
                "training_started": False,
                "processes_modified": False,
                "model_weights_loaded": False,
            },

            "warnings": [
                "Training progress reflects saved checkpoints.",
                "GPU and process information are sampled independently.",
                "ETA may change during training.",
            ],
        }


def main() -> None:

    parser = argparse.ArgumentParser(
        description="NeuralForge AI Training Monitor",
    )

    parser.add_argument(
        "--model",
        default="qwen25_1_5b_lora_v2",
    )

    parser.add_argument(
        "--section",
        choices=[
            "summary",
            "health",
            "processes",
            "gpu",
            "metrics",
            "eta",
            "models",
            "model",
        ],
        default="summary",
    )

    args = parser.parse_args()

    service = TrainingMonitorService()

    handlers = {
        "summary": lambda: service.summary(args.model),
        "health": service.health,
        "processes": service.get_processes,
        "gpu": service.get_gpu,
        "metrics": lambda: service.get_metrics(args.model),
        "eta": lambda: service.get_eta(args.model),
        "models": service.get_models,
        "model": lambda: service.get_model(args.model),
    }

    result = handlers[args.section]()

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
    )


if __name__ == "__main__":
    main()
