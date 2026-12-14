from __future__ import annotations
import json
import math
from ai_engine.training_monitor.gpu_monitor import GPUMonitor
from ai_engine.training_monitor.process_monitor import ProcessMonitor


class GPUMemoryManager:
    VERSION = "1.0.0"

    def __init__(
        self,
        reserve_mb: float = 1024,
    ):
        if not math.isfinite(reserve_mb) or reserve_mb < 0:
            raise ValueError("Invalid memory reserve")

        self.reserve_mb = reserve_mb

        self.gpu_monitor = GPUMonitor()
        self.process_monitor = ProcessMonitor()

    def get_gpu_status(self) -> dict:
        return self.gpu_monitor.summary()

    def get_training_status(self) -> dict:
        return self.process_monitor.summary()

    def check_availability(
        self,
        required_memory_mb: float = 4096,
        gpu_index: int = 0,
    ) -> dict:

        if (
            not math.isfinite(required_memory_mb)
            or required_memory_mb <= 0
        ):
            raise ValueError("Invalid memory requirement")

        gpu_status = self.get_gpu_status()
        training_status = self.get_training_status()

        result = {
            "status": "unavailable",
            "allowed": False,
            "gpu_index": gpu_index,
            "gpu_name": None,
            "required_memory_mb": required_memory_mb,
            "reserve_mb": self.reserve_mb,
            "free_memory_mb": None,
            "usable_memory_mb": None,
            "training_detected": None,
            "reasons": [],
        }

        if training_status.get("status") != "online":
            result["reasons"].append(
                "Training status could not be verified"
            )

        elif training_status.get("training_detected") is True:
            result["training_detected"] = True
            result["reasons"].append(
                "Active training process detected"
            )

        elif training_status.get("training_detected") is False:
            result["training_detected"] = False

        else:
            result["reasons"].append(
                "Unknown training state"
            )

        gpu = next(
            (
                item
                for item in gpu_status.get("gpus", [])
                if item.get("index") == gpu_index
            ),
            None,
        )

        if gpu_status.get("status") not in ("online", "partial"):
            result["reasons"].append(
                "GPU monitoring unavailable"
            )

        if gpu is None:
            result["reasons"].append(
                "GPU not found"
            )
            return result

        result["gpu_name"] = gpu.get("name")

        free_memory = gpu.get("memory_free_mb")

        if (
            not isinstance(free_memory, (int, float))
            or not math.isfinite(free_memory)
            or free_memory < 0
        ):
            result["reasons"].append(
                "GPU memory information unavailable"
            )
            return result

        usable_memory = max(
            0,
            free_memory - self.reserve_mb,
        )

        result["free_memory_mb"] = free_memory
        result["usable_memory_mb"] = round(
            usable_memory, 2
        )

        if usable_memory < required_memory_mb:
            result["reasons"].append(
                "Insufficient GPU memory"
            )

        result["allowed"] = not result["reasons"]

        result["status"] = (
            "available"
            if result["allowed"]
            else "blocked"
        )

        return result

    def status(self) -> dict:
        gpu = self.get_gpu_status()
        training = self.get_training_status()

        online = (
            gpu.get("status") == "online"
            and training.get("status") == "online"
        )

        return {
            "status": "online" if online else "degraded",
            "version": self.VERSION,
            "mode": "read_only",
            "reserve_mb": self.reserve_mb,
            "gpu": gpu,
            "training": {
                "status": training.get("status"),
                "training_detected": training.get(
                    "training_detected"
                ),
                "active_training_processes": training.get(
                    "active_training_processes"
                ),
            },
            "model_weights_loaded": False,
            "processes_modified": False,
        }


if __name__ == "__main__":
    manager = GPUMemoryManager()
    print(json.dumps({
        "engine": manager.status(),
        "availability": manager.check_availability(
            required_memory_mb=4096
        ),
    }, indent=2, ensure_ascii=False))
