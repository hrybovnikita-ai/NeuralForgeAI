"""
NeuralForge AI — Training Metrics Reader.

Read-only checkpoint metrics monitoring.
"""

from __future__ import annotations

import argparse
import json
import math
import re

from pathlib import Path
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"


class MetricsReader:
    VERSION = "1.0.0"
    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
    ):
        self.models_dir = Path(models_dir).resolve()

    @staticmethod
    def read_json(path: Path) -> dict:

        try:
            with path.open(
                "r",
                encoding="utf-8",
            ) as file:

                data = json.load(file)

            return data if isinstance(data, dict) else {}

        except (OSError, ValueError):
            return {}

    @staticmethod
    def number(value):
        if isinstance(value, bool):
            return None

        if isinstance(value, (int, float)):
            if math.isfinite(value):
                return value

        return None

    def find_latest_checkpoint(
        self,
        model_dir: Path,
    ) -> Path | None:

        candidates = []
        if not model_dir.is_dir():
            return None

        for path in model_dir.glob("checkpoint-*"):

            match = re.fullmatch(
                r"checkpoint-(\d+)",
                path.name,
            )

            if not match or not path.is_dir():
                continue

            state = self.read_json(
                path / "trainer_state.json",
            )

            step = int(match.group(1))

            if state.get("global_step") != step:
                continue

            candidates.append((step, path))

        if not candidates:
            return None

        candidates.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        return candidates[0][1]

    def extract_history(
        self,
        state: dict,
    ) -> list[dict]:

        history = []
        raw_history = state.get("log_history", [])

        if not isinstance(raw_history, list):
            return history

        for entry in raw_history:
            if not isinstance(entry, dict):
                continue

            history.append({
                "step": self.number(
                    entry.get("step"),
                ),

                "epoch": self.number(
                    entry.get("epoch"),
                ),

                "loss": self.number(
                    entry.get("loss"),
                ),

                "eval_loss": self.number(
                    entry.get("eval_loss"),
                ),

                "learning_rate": self.number(
                    entry.get("learning_rate"),
                ),

                "grad_norm": self.number(
                    entry.get("grad_norm"),
                ),

                "token_accuracy": self.number(
                    entry.get(
                        "mean_token_accuracy",
                        entry.get("token_accuracy"),
                    ),
                ),

                "eval_token_accuracy": self.number(
                    entry.get(
                        "eval_mean_token_accuracy",
                        entry.get("eval_token_accuracy"),
                    ),
                ),
            })

        return history

    @staticmethod
    def latest_value(
        history: list[dict],
        key: str,
    ):

        for entry in reversed(history):
            value = entry.get(key)
            if value is not None:
                return value
        return None

    def read_model(
        self,
        model_name: str,
    ) -> dict:

        model_dir = (
            self.models_dir / model_name
        ).resolve()

        if not model_dir.is_relative_to(
            self.models_dir,
        ):
            raise ValueError("Invalid model directory")

        result = {
            "status": "unavailable",
            "version": self.VERSION,
            "mode": "read_only",

            "model_name": model_name,

            "checked_at": datetime.now(
                timezone.utc,
            ).isoformat(),

            "source": "saved_checkpoint",

            "checkpoint": None,
            "checkpoint_updated_at": None,

            "global_step": None,
            "max_steps": None,
            "remaining_steps": None,
            "progress": None,
            "epoch": None,

            "training_loss": None,
            "validation_loss": None,
            "learning_rate": None,
            "grad_norm": None,

            "token_accuracy": None,
            "eval_token_accuracy": None,

            "best_metric": None,
            "best_checkpoint": None,

            "history": [],
            "warnings": [],
        }

        checkpoint = self.find_latest_checkpoint(
            model_dir,
        )

        if checkpoint is None:
            result["warnings"].append(
                "No readable trainer_state.json found",
            )
            return result

        state_path = checkpoint / "trainer_state.json"

        state = self.read_json(state_path)

        if not state:
            result["warnings"].append(
                "Checkpoint state is unavailable",
            )
            return result

        history = self.extract_history(state)

        current_step = self.number(
            state.get("global_step"),
        )

        max_steps = self.number(
            state.get("max_steps"),
        )

        progress = None
        remaining_steps = None

        if (
            current_step is not None
            and max_steps is not None
            and max_steps > 0
        ):

            progress = round(
                current_step / max_steps * 100,
                2,
            )

            remaining_steps = max(
                0,
                max_steps - current_step,
            )

        try:
            updated_at = datetime.fromtimestamp(
                state_path.stat().st_mtime,
                tz=timezone.utc,
            ).isoformat()

        except OSError:
            updated_at = None

        result.update({

            "status": "online",

            "checkpoint": checkpoint.name,

            "checkpoint_updated_at": updated_at,

            "global_step": current_step,

            "max_steps": max_steps,

            "remaining_steps": remaining_steps,

            "progress": progress,

            "epoch": self.number(
                state.get("epoch"),
            ),

            "training_loss": self.latest_value(
                history,
                "loss",
            ),

            "validation_loss": self.latest_value(
                history,
                "eval_loss",
            ),

            "learning_rate": self.latest_value(
                history,
                "learning_rate",
            ),

            "grad_norm": self.latest_value(
                history,
                "grad_norm",
            ),

            "token_accuracy": self.latest_value(
                history,
                "token_accuracy",
            ),

            "eval_token_accuracy": self.latest_value(
                history,
                "eval_token_accuracy",
            ),

            "best_metric": self.number(
                state.get("best_metric"),
            ),

            "best_checkpoint": state.get(
                "best_model_checkpoint",
            ),

            "history": history,
        })

        result["warnings"].append(
            "Metrics reflect the latest saved checkpoint, "
            "not the current live training step.",
        )

        return result

    def summary(self) -> dict:
        models = []
        if self.models_dir.is_dir():
            for path in sorted(
                self.models_dir.iterdir(),
            ):

                if not path.is_dir():
                    continue

                if self.find_latest_checkpoint(path):

                    models.append(
                        self.read_model(path.name),
                    )

        return {
            "status": "online",
            "version": self.VERSION,
            "mode": "read_only",
            "checked_at": datetime.now(
                timezone.utc,
            ).isoformat(),
            "total_models": len(models),
            "models": models,
        }


def main() -> None:

    parser = argparse.ArgumentParser(
        description="NeuralForge Training Metrics Reader",
    )

    parser.add_argument(
        "--model",
        default=None,
        help="Model directory name",
    )

    args = parser.parse_args()

    reader = MetricsReader()

    if args.model:
        result = reader.read_model(args.model)

    else:
        result = reader.summary()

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
