from __future__ import annotations

import argparse
import json
import shlex

from dataclasses import dataclass, asdict
from pathlib import Path
from .checkpoint_manager import CheckpointManager
from .validator import CheckpointValidator


ROOT = Path(__file__).resolve().parents[2]


def get_gpu_python() -> str:
    candidates = [
        ROOT / ".venv-gpu" / "Scripts" / "python.exe",
        ROOT / ".venv-gpu" / "bin" / "python",
    ]

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    raise RuntimeError(
        "GPU Python environment not found. "
        "Please configure .venv-gpu."
    )


def checkpoint_uses_hq_corpus(checkpoint: Path) -> bool:
    """True when the checkpoint fingerprint matches datasets/llm_v3_hq."""
    try:
        import torch

        from ai_engine.llm_v3.integrity import (
            combine_fingerprints,
            tokenizer_fingerprint,
        )

        ckpt = torch.load(
            checkpoint, map_location="cpu", weights_only=False, mmap=True
        )
        stored = ckpt.get("dataset_fingerprint")
        del ckpt
        if not stored:
            return False
        memmap = ROOT / "datasets" / "llm_v3_hq" / "memmap"
        parts = [
            json.loads((memmap / split / "meta.json").read_text(encoding="utf-8"))[
                "fingerprint"
            ]
            for split in ("train", "validation")
        ]
        tok = tokenizer_fingerprint(ROOT / "models" / "llm_v3" / "tokenizer.json")
        return stored in (combine_fingerprints(*parts, tok), parts[0])
    except Exception:
        return False


@dataclass
class RecoveryPlan:
    model_name: str
    checkpoint: str
    checkpoint_type: str
    current_step: int
    target_steps: int
    remaining_steps: int
    progress: float
    command: list[str]
    warnings: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


class TrainingRecovery:
    def __init__(self):
        self.manager = CheckpointManager()
        self.validator = CheckpointValidator()

    def prepare_qwen(
        self,
        model_name: str = "qwen25_1_5b_lora_v2",
        target_steps: int = 1200,
    ) -> RecoveryPlan:

        if model_name != "qwen25_1_5b_lora_v2":
            raise ValueError(
                "Only the Qwen v2 training profile is supported"
            )

        checkpoint = self.manager.latest_checkpoint(
            model_name
        )

        if checkpoint is None:
            raise FileNotFoundError(
                f"No complete checkpoint for {model_name}"
            )

        result = self.validator.validate(
            checkpoint.path
        )

        if not result.valid:
            raise RuntimeError(
                "; ".join(result.errors)
            )

        if result.step < 0:
            raise ValueError(
                "Unknown checkpoint step"
            )

        saved_target = result.metadata.get(
            "max_steps"
        )

        if saved_target != target_steps:
            raise ValueError(
                "Target differs from original training run"
            )

        if target_steps <= result.step:
            raise ValueError(
                "Training target has already been reached"
            )

        if result.metadata.get("model") != (
            "Qwen/Qwen2.5-1.5B-Instruct"
        ):
            raise ValueError(
                "Unexpected base model"
            )

        if result.metadata.get("lora_rank") != 16:
            raise ValueError(
                "Unexpected LoRA rank"
            )

        output_dir = Path(
            checkpoint.path
        ).parent

        command = [
            get_gpu_python(),
            "-m",
            "ai_engine.qwen_lora.train",
            "--model-id",
            "Qwen/Qwen2.5-1.5B-Instruct",
            "--dataset-dir",
            str(
                ROOT
                / "datasets"
                / "qwen_instruct_expanded"
            ),
            "--output-dir",
            str(output_dir),
            "--max-steps",
            str(target_steps),
            "--batch-size",
            "1",
            "--grad-accum",
            "16",
            "--lr",
            "0.00005",
            "--lora-r",
            "16",
            "--max-seq-len",
            "768",
            "--device",
            "cuda",
            "--resume",
            checkpoint.path,
        ]

        return RecoveryPlan(
            model_name=model_name,
            checkpoint=checkpoint.path,
            checkpoint_type="lora",
            current_step=result.step,
            target_steps=target_steps,
            remaining_steps=(
                target_steps - result.step
            ),
            progress=round(
                result.step / target_steps * 100,
                2,
            ),
            command=command,
            warnings=[
                *result.warnings,
                "Verify original dataset and training settings.",
                "Do not launch while another GPU training is active.",
                "Use the GPU Python environment.",
            ],
        )

    def prepare_llm(
        self,
        target_steps: int = 2000,
        checkpoint_name: str = "interrupt.pt",
        hq: bool | None = None,
    ) -> RecoveryPlan:

        if checkpoint_name not in {
            "interrupt.pt",
            "last.pt",
            "best.pt",
        }:
            raise ValueError(
                "Unsupported checkpoint name"
            )

        checkpoint = (
            ROOT
            / "models"
            / "llm_v3"
            / checkpoint_name
        )

        result = self.validator.validate(
            checkpoint
        )

        if not result.valid:
            raise RuntimeError(
                "; ".join(result.errors)
            )

        if result.step < 0:
            raise ValueError(
                "Unknown checkpoint step"
            )

        if target_steps <= result.step:
            raise ValueError(
                "Training target has already been reached"
            )

        remaining = (
            target_steps - result.step
        )

        if hq is None:
            # Pick the corpus whose combined fingerprint the checkpoint was
            # trained on, so the planned command passes strict validation.
            hq = checkpoint_uses_hq_corpus(checkpoint)

        command = [
            get_gpu_python(),
            "-m",
            "ai_engine.llm_v3.training",
            "--resume",
            str(checkpoint),
            "--extend-steps",
            str(remaining),
            "--batch-size",
            "2",
            "--device",
            "cuda",
            "--eval-before",
        ]

        if hq:
            command.append("--hq")

        return RecoveryPlan(
            model_name="llm_v3",
            checkpoint=str(checkpoint),
            checkpoint_type="pytorch",
            current_step=result.step,
            target_steps=target_steps,
            remaining_steps=remaining,
            progress=round(
                result.step / target_steps * 100,
                2,
            ),
            command=command,
            warnings=[
                *result.warnings,
                "Verify whether the original run used --hq.",
                "Verify dataset and tokenizer fingerprints.",
                "Do not launch while Qwen training is active.",
                "Use the GPU Python environment.",
            ],
        )


# ==========================================
# COMMAND LINE INTERFACE
# ==========================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NeuralForge Training Recovery"
    )

    parser.add_argument(
        "--model",
        choices=["qwen", "llm"],
        required=True,
    )

    parser.add_argument(
        "--target-steps",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--hq",
        action="store_true",
    )

    args = parser.parse_args()

    recovery = TrainingRecovery()

    if args.model == "qwen":

        plan = recovery.prepare_qwen(
            target_steps=(
                1200
                if args.target_steps is None
                else args.target_steps
            )
        )

    else:

        plan = recovery.prepare_llm(
            target_steps=(
                2000
                if args.target_steps is None
                else args.target_steps
            ),
            hq=True if args.hq else None,
        )

    print(
        json.dumps(
            plan.to_dict(),
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\nRecovery command:\n")

    print(
        shlex.join(plan.command)
    )

    print(
        "\nDRY RUN: training was not started."
    )
