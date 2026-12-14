from __future__ import annotations

import hashlib
import json
import zipfile

from dataclasses import dataclass, asdict, field
from pathlib import Path

from .checkpoint_manager import CheckpointManager


@dataclass
class ValidationResult:
    path: str
    checkpoint_type: str
    valid: bool = False
    step: int = -1
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class CheckpointValidator:
    def __init__(self):
        self.manager = CheckpointManager()

    @staticmethod
    def calculate_checksum(
        path: str | Path,
    ) -> str:

        checksum = hashlib.sha256()

        with Path(path).open("rb") as file:
            while chunk := file.read(1024 * 1024):
                checksum.update(chunk)

        return checksum.hexdigest()

    @staticmethod
    def validate_archive(path: Path) -> None:
        if not zipfile.is_zipfile(path):
            raise ValueError(
                f"Unsupported or invalid archive: {path.name}"
            )

        with zipfile.ZipFile(path) as archive:
            damaged = archive.testzip()

            if damaged is not None:
                raise ValueError(
                    f"Corrupted archive entry: {damaged}"
                )

    def validate_lora(
        self,
        path: Path,
    ) -> ValidationResult:

        result = ValidationResult(
            path=str(path),
            checkpoint_type="lora",
        )

        try:
            info = self.manager.inspect_lora(path)
            result.step = info.step

            if not info.complete:
                result.errors.append(
                    "Incomplete checkpoint structure"
                )
                return result

            config = json.loads(
                (path / "adapter_config.json").read_text(
                    encoding="utf-8"
                )
            )

            state = json.loads(
                (path / "trainer_state.json").read_text(
                    encoding="utf-8"
                )
            )

            if config.get("peft_type") != "LORA":
                raise ValueError("Invalid PEFT type")

            from safetensors import safe_open

            weights = path / "adapter_model.safetensors"

            with safe_open(
                str(weights),
                framework="pt",
                device="cpu",
            ) as tensors:

                keys = list(tensors.keys())

                if not keys:
                    raise ValueError("No adapter tensors")

                if not any("lora_A" in key for key in keys):
                    raise ValueError("Missing LoRA A tensors")

                if not any("lora_B" in key for key in keys):
                    raise ValueError("Missing LoRA B tensors")

                result.metadata["tensor_count"] = len(keys)

            for name in (
                "optimizer.pt",
                "scheduler.pt",
                "rng_state.pth",
            ):
                self.validate_archive(path / name)

            result.metadata.update({
                "model": config.get(
                    "base_model_name_or_path"
                ),
                "lora_rank": config.get("r"),
                "lora_alpha": config.get("lora_alpha"),
                "global_step": state.get("global_step"),
                "max_steps": state.get("max_steps"),
                "epoch": state.get("epoch"),
                "best_metric": state.get("best_metric"),
                "sha256": self.calculate_checksum(weights),
            })

            result.valid = True

            result.warnings.append(
                "Optimizer compatibility and numerical "
                "tensor values have not been verified."
            )

        except Exception as error:
            result.errors.append(str(error))

        return result

    def validate_pytorch(
        self,
        path: Path,
    ) -> ValidationResult:

        result = ValidationResult(
            path=str(path),
            checkpoint_type="pytorch",
        )

        try:
            self.validate_archive(path)

            import torch

            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )

            if not isinstance(checkpoint, dict):
                raise ValueError(
                    "Invalid checkpoint format"
                )

            result.metadata["keys"] = [
                str(key) for key in checkpoint.keys()
            ]

            for key in ("global_step", "step", "steps"):
                value = checkpoint.get(key)

                if isinstance(value, int) and not isinstance(value, bool):
                    result.step = value
                    break

            model_state = None

            for key in (
                "model",
                "model_state_dict",
                "model_state",
                "state_dict",
            ):
                candidate = checkpoint.get(key)

                if isinstance(candidate, dict) and candidate:
                    model_state = candidate
                    break

            if model_state is None:
                raise ValueError(
                    "Model state dictionary not found"
                )

            tensor_count = sum(
                isinstance(value, torch.Tensor)
                for value in model_state.values()
            )

            if tensor_count == 0:
                raise ValueError("No model tensors found")

            result.metadata["tensor_count"] = tensor_count

            result.metadata["sha256"] = (
                self.calculate_checksum(path)
            )

            result.valid = True

            if result.step < 0:
                result.warnings.append(
                    "Training step could not be determined"
                )

            result.warnings.append(
                "Model architecture and optimizer "
                "compatibility require separate verification."
            )

        except Exception as error:
            result.errors.append(str(error))

        return result

    def validate(
        self,
        path: str | Path,
    ) -> ValidationResult:

        path = Path(path).resolve()

        if not path.exists():
            return ValidationResult(
                path=str(path),
                checkpoint_type="unknown",
                errors=["Checkpoint not found"],
            )

        if path.is_dir():
            return self.validate_lora(path)

        if path.suffix in {".pt", ".pth"}:
            return self.validate_pytorch(path)

        return ValidationResult(
            path=str(path),
            checkpoint_type="unknown",
            errors=["Unsupported checkpoint format"],
        )


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="NeuralForge Checkpoint Validator"
    )

    parser.add_argument("path")

    args = parser.parse_args()

    validator = CheckpointValidator()

    result = validator.validate(args.path)

    print(
        json.dumps(
            result.to_dict(),
            indent=2,
            ensure_ascii=False,
        )
    )

    raise SystemExit(0 if result.valid else 1)
