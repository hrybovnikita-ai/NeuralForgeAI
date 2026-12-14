"""
NeuralForge AI — Training ETA Calculator.

Read-only estimation based on saved checkpoints.
"""

from __future__ import annotations

import argparse
import json
import re

from pathlib import Path
from datetime import datetime, timezone, timedelta

from .metrics_reader import MetricsReader


ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"


class ETACalculator:
    VERSION = "1.0.0"
    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
    ):
        self.models_dir = Path(models_dir).resolve()
        self.reader = MetricsReader(
            self.models_dir,
        )

    @staticmethod
    def format_duration(seconds: float) -> str:

        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def checkpoint_history(
        self,
        model_name: str,
    ) -> list[dict]:

        model_dir = (
            self.models_dir / model_name
        ).resolve()

        if not model_dir.is_relative_to(
            self.models_dir,
        ):
            raise ValueError("Invalid model directory")

        history = []

        if not model_dir.is_dir():
            return history

        for path in model_dir.glob("checkpoint-*"):

            match = re.fullmatch(
                r"checkpoint-(\d+)",
                path.name,
            )

            if not match:
                continue

            state_path = path / "trainer_state.json"
            state = self.reader.read_json(state_path)
            step = int(match.group(1))

            if state.get("global_step") != step:
                continue

            try:
                timestamp = state_path.stat().st_mtime

            except OSError:
                continue

            history.append({
                "step": step,
                "timestamp": timestamp,
                "checkpoint": path.name,
            })

        return sorted(
            history,
            key=lambda item: item["step"],
        )

    def calculate(
        self,
        model_name: str,
    ) -> dict:

        metrics = self.reader.read_model(model_name)
        history = self.checkpoint_history(model_name)

        result = {
            "status": "unavailable",
            "version": self.VERSION,
            "mode": "read_only",
            "model_name": model_name,

            "checked_at": datetime.now(
                timezone.utc,
            ).isoformat(),

            "current_step": metrics["global_step"],
            "target_steps": metrics["max_steps"],
            "remaining_steps": metrics["remaining_steps"],
            "progress": metrics["progress"],

            "seconds_per_step": None,
            "steps_per_second": None,
            "steps_per_minute": None,

            "estimated_remaining_seconds": None,
            "estimated_remaining_time": None,
            "estimated_completion_at": None,

            "checkpoint_samples": len(history),
            "source": "checkpoint_timestamps",
            "warnings": [],
        }

        remaining = metrics["remaining_steps"]
        if remaining is None:
            result["warnings"].append(
                "Training progress is unavailable",
            )

            return result

        if remaining == 0:
            result.update({
                "status": "target_reached",
                "estimated_remaining_seconds": 0,
                "estimated_remaining_time": "00:00:00",
            })

            return result

        if len(history) < 2:

            result["warnings"].append(
                "At least two checkpoints are required",
            )

            return result

        previous = history[-2]
        latest = history[-1]

        if latest["step"] != metrics["global_step"]:
            result["warnings"].append(
                "Checkpoint changed during sampling. Retry.",
            )

            return result

        step_difference = (
            latest["step"] - previous["step"]
        )

        time_difference = (
            latest["timestamp"] - previous["timestamp"]
        )

        if step_difference <= 0 or time_difference <= 0:

            result["warnings"].append(
                "Invalid checkpoint timing",
            )

            return result

        seconds_per_step = (
            time_difference / step_difference
        )

        steps_per_second = 1 / seconds_per_step

        estimated_seconds = (
            remaining * seconds_per_step
        )

        checkpoint_time = datetime.fromtimestamp(
            latest["timestamp"],
            tz=timezone.utc,
        )

        completion = checkpoint_time + timedelta(
            seconds=estimated_seconds,
        )

        result.update({
            "status": "online",

            "seconds_per_step": round(
                seconds_per_step, 4,
            ),

            "steps_per_second": round(
                steps_per_second, 4,
            ),

            "steps_per_minute": round(
                steps_per_second * 60, 2,
            ),

            "estimated_remaining_seconds": round(
                estimated_seconds, 2,
            ),

            "estimated_remaining_time":
                self.format_duration(estimated_seconds),

            "estimated_completion_at":
                completion.isoformat(),
        })

        result["warnings"].append(
            "ETA is based on the last two saved checkpoints. "
            "Pauses, validation and checkpoint saving "
            "may affect accuracy.",
        )

        result["warnings"].append(
            "Remaining time is measured from the latest "
            "checkpoint, not from the current live step.",
        )

        return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NeuralForge Training ETA Calculator",
    )

    parser.add_argument(
        "--model",
        default="qwen25_1_5b_lora_v2",
    )

    args = parser.parse_args()
    calculator = ETACalculator()

    result = calculator.calculate(
        args.model,
    )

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
