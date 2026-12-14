
"""
NeuralForge AI — Training Process Monitor.

Read-only detection of local AI training processes.
"""

from __future__ import annotations

import argparse
import json
import os
import time

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import psutil


@dataclass
class TrainingProcess:
    pid: int
    parent_pid: int
    model_name: str
    training_module: str
    status: str
    command: list[str]
    working_directory: str | None
    started_at: str
    elapsed_seconds: float
    cpu_percent: float | None
    memory_mb: float
    target_steps: int | None
    output_directory: str | None
    resume_checkpoint: str | None
    device: str | None

    def to_dict(self) -> dict:
        return asdict(self)


class ProcessMonitor:

    TRAINING_MODULES = {
        "ai_engine.qwen_lora.train": "Qwen LoRA",
        "ai_engine.llm_v3.training": "NeuralForge LLM v3",
        "ai_engine.mnist_training": "MNIST",
        "ai_engine.vision_training": "Vision CNN",
        "ai_engine.resnet_training": "ResNet",
        "ai_engine.transfer_training": "Transfer Learning",
    }

    @staticmethod
    def get_argument(
        command: list[str],
        argument: str,
    ) -> str | None:

        for index, value in enumerate(command):
            if value == argument:
                if index + 1 < len(command):
                    return command[index + 1]

            if value.startswith(f"{argument}="):
                return value.split("=", 1)[1]

        return None

    @classmethod
    def detect_training_module(
        cls,
        command: list[str],
    ) -> str | None:

        for index, value in enumerate(command):
            if value == "-m" and index + 1 < len(command):
                module = command[index + 1]

                if module in cls.TRAINING_MODULES:
                    return module

        for value in command[1:]:
            normalized = value.replace("\\", "/")

            for module in cls.TRAINING_MODULES:
                script = module.replace(".", "/") + ".py"

                if (
                    normalized == script
                    or normalized.endswith("/" + script)
                ):
                    return module

        return None

    @classmethod
    def detect_model_name(
        cls,
        module: str,
        command: list[str],
    ) -> str:

        model_id = cls.get_argument(
            command,
            "--model-id",
        )

        if model_id:
            return model_id

        return cls.TRAINING_MODULES.get(
            module,
            "Unknown Model",
        )

    @classmethod
    def detect_target_steps(
        cls,
        command: list[str],
    ) -> int | None:

        value = cls.get_argument(
            command,
            "--max-steps",
        )

        if value is None:
            return None

        try:
            steps = int(value)
            return steps if steps > 0 else None

        except (TypeError, ValueError):
            return None

    @staticmethod
    def is_python_process(name: str) -> bool:
        name = name.lower()

        return (
            name.startswith("python")
            or name in {"py.exe", "py"}
        )

    def inspect_process(
        self,
        process: psutil.Process,
    ) -> TrainingProcess | None:

        try:
            if process.pid == os.getpid():
                return None

            with process.oneshot():

                name = process.name()

                if not self.is_python_process(name):
                    return None

                command = process.cmdline()

                if not command:
                    return None

                module = self.detect_training_module(
                    command,
                )

                if module is None:
                    return None

                status = process.status()

                if status in {
                    psutil.STATUS_ZOMBIE,
                    psutil.STATUS_DEAD,
                }:
                    return None

                created = process.create_time()

                started_at = datetime.fromtimestamp(
                    created,
                    tz=timezone.utc,
                ).isoformat()

                elapsed = max(
                    0.0,
                    time.time() - created,
                )

                memory_mb = (
                    process.memory_info().rss
                    / 1024
                    / 1024
                )

                # Lifetime average CPU utilization.
                # This is not an instantaneous CPU sample.
                cpu_times = process.cpu_times()

                cpu_percent = (
                    round(
                        (
                            cpu_times.user
                            + cpu_times.system
                        ) / elapsed * 100,
                        2,
                    )
                    if elapsed > 0
                    else None
                )

                try:
                    working_directory = process.cwd()

                except (
                    psutil.AccessDenied,
                    psutil.NoSuchProcess,
                ):
                    working_directory = None

                return TrainingProcess(
                    pid=process.pid,
                    parent_pid=process.ppid(),

                    model_name=self.detect_model_name(
                        module,
                        command,
                    ),

                    training_module=module,

                    status=status,

                    command=command,

                    working_directory=working_directory,

                    started_at=started_at,

                    elapsed_seconds=round(
                        elapsed,
                        2,
                    ),

                    cpu_percent=cpu_percent,

                    memory_mb=round(
                        memory_mb,
                        2,
                    ),

                    target_steps=self.detect_target_steps(
                        command,
                    ),

                    output_directory=self.get_argument(
                        command,
                        "--output-dir",
                    ),

                    resume_checkpoint=self.get_argument(
                        command,
                        "--resume",
                    ),

                    device=self.get_argument(
                        command,
                        "--device",
                    ),
                )

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
            psutil.ZombieProcess,
            OSError,
        ):
            return None

    def discover(self) -> list[TrainingProcess]:

        processes: list[TrainingProcess] = []

        for process in psutil.process_iter():

            result = self.inspect_process(
                process,
            )

            if result is not None:
                processes.append(result)

        processes.sort(
            key=lambda item: item.started_at,
        )

        return processes

    def get_process(
        self,
        pid: int,
    ) -> TrainingProcess | None:

        try:
            process = psutil.Process(pid)

            return self.inspect_process(
                process,
            )

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
        ):
            return None

    def summary(self) -> dict:

        processes = self.discover()

        return {
            "status": "online",
            "version": "1.0.0",
            "mode": "read_only",

            "checked_at": datetime.now(
                timezone.utc,
            ).isoformat(),

            "active_training_processes": len(
                processes,
            ),

            "training_detected": bool(
                processes,
            ),

            "total_memory_mb": round(
                sum(
                    process.memory_mb
                    for process in processes
                ),
                2,
            ),

            "models": sorted({
                process.model_name
                for process in processes
            }),

            "processes": [
                process.to_dict()
                for process in processes
            ],
        }


def main() -> None:

    parser = argparse.ArgumentParser(
        description="NeuralForge Training Process Monitor",
    )

    parser.add_argument(
        "--watch",
        action="store_true",
        help="Continuously monitor training processes",
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Refresh interval in seconds",
    )

    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("--interval must be greater than zero")

    monitor = ProcessMonitor()

    try:
        while True:

            print(
                json.dumps(
                    monitor.summary(),
                    indent=2,
                    ensure_ascii=False,
                ),
                flush=True,
            )

            if not args.watch:
                break

            time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\nTraining Process Monitor stopped.")


if __name__ == "__main__":
    main()
