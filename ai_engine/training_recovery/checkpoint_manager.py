from __future__ import annotations

import json
import re

from dataclasses import dataclass, asdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"


@dataclass
class CheckpointInfo:
    model_name: str
    path: str
    step: int
    size_mb: float
    checkpoint_type: str
    complete: bool
    modified_at: float

    def to_dict(self) -> dict:
        return asdict(self)


class CheckpointManager:
    REQUIRED_LORA_FILES = (
        "adapter_model.safetensors",
        "adapter_config.json",
        "optimizer.pt",
        "scheduler.pt",
        "trainer_state.json",
        "rng_state.pth",
    )

    def __init__(
        self,
        models_dir: str | Path = MODELS_DIR,
    ):
        self.models_dir = Path(models_dir).resolve()

    @staticmethod
    def read_json(path: Path) -> dict:
        try:
            data = json.loads(
                path.read_text(encoding="utf-8")
            )
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    @staticmethod
    def get_size_mb(path: Path) -> float:
        try:
            if path.is_file():
                size = path.stat().st_size
            else:
                size = sum(
                    file.stat().st_size
                    for file in path.rglob("*")
                    if file.is_file()
                )

            return round(size / (1024 ** 2), 2)

        except OSError:
            return 0.0

    def inspect_lora(
        self,
        path: Path,
    ) -> CheckpointInfo:

        state = self.read_json(
            path / "trainer_state.json"
        )

        match = re.fullmatch(
            r"checkpoint-(\d+)",
            path.name,
        )

        expected_step = int(match.group(1)) if match else -1
        step = state.get("global_step", -1)

        valid_step = (
            isinstance(step, int)
            and not isinstance(step, bool)
            and step >= 0
            and step == expected_step
        )

        complete = valid_step and all(
            (path / name).is_file()
            and (path / name).stat().st_size > 0
            for name in self.REQUIRED_LORA_FILES
        )

        return CheckpointInfo(
            model_name=path.parent.name,
            path=str(path),
            step=step if valid_step else expected_step,
            size_mb=self.get_size_mb(path),
            checkpoint_type="lora",
            complete=complete,
            modified_at=path.stat().st_mtime,
        )

    def inspect_pytorch(
        self,
        path: Path,
    ) -> CheckpointInfo:

        # Do not deserialize model weights during discovery.
        # Exact training step requires separate validation.

        return CheckpointInfo(
            model_name=path.parent.name,
            path=str(path),
            step=-1,
            size_mb=self.get_size_mb(path),
            checkpoint_type="pytorch",
            complete=False,
            modified_at=path.stat().st_mtime,
        )

    def discover(self) -> list[CheckpointInfo]:
        checkpoints = []

        if not self.models_dir.is_dir():
            return checkpoints

        for path in self.models_dir.rglob("*"):
            try:
                if (
                    path.is_dir()
                    and re.fullmatch(
                        r"checkpoint-\d+",
                        path.name,
                    )
                ):
                    checkpoints.append(
                        self.inspect_lora(path)
                    )

                elif (
                    path.is_file()
                    and path.name in {
                        "best.pt",
                        "last.pt",
                        "interrupt.pt",
                    }
                ):
                    checkpoints.append(
                        self.inspect_pytorch(path)
                    )

            except OSError:
                continue

        return sorted(
            checkpoints,
            key=lambda item: (
                item.step,
                item.modified_at,
            ),
            reverse=True,
        )

    def get_checkpoints(
        self,
        model_name: str,
    ) -> list[CheckpointInfo]:

        return [
            checkpoint
            for checkpoint in self.discover()
            if checkpoint.model_name == model_name
        ]

    def latest_checkpoint(
        self,
        model_name: str,
    ) -> CheckpointInfo | None:

        checkpoints = [
            checkpoint
            for checkpoint in self.get_checkpoints(
                model_name
            )
            if checkpoint.complete
        ]

        return checkpoints[0] if checkpoints else None

    def summary(self) -> dict:
        checkpoints = self.discover()
        return {
            "total_checkpoints": len(checkpoints),
            "structurally_complete": sum(
                item.complete for item in checkpoints
            ),
            "unverified_or_incomplete": sum(
                not item.complete for item in checkpoints
            ),
            "total_size_mb": round(
                sum(item.size_mb for item in checkpoints),
                2,
            ),
            "models": sorted({
                item.model_name
                for item in checkpoints
            }),
            "checkpoints": [
                item.to_dict()
                for item in checkpoints
            ],
        }


if __name__ == "__main__":
    manager = CheckpointManager()
    print(
        json.dumps(
            manager.summary(),
            indent=2,
            ensure_ascii=False,
        )
    )
