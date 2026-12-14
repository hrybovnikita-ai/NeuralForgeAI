from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from tokenizers import Tokenizer

from ai_engine.llm_v3.config import ModelConfig
from ai_engine.llm_v3.dataset import dataset_fingerprint

from ai_engine.llm_v3.integrity import (
    tokenizer_fingerprint,
    combine_fingerprints,
)

ROOT = Path(__file__).resolve().parents[2]


class TrainingCompatibilityValidator:

    VERSION = "1.0.0"

    @staticmethod
    def sha256(path: Path) -> str:
        digest = hashlib.sha256()

        with path.open("rb") as file:
            for chunk in iter(
                lambda: file.read(1024 * 1024), b""
            ):
                digest.update(chunk)

        return digest.hexdigest()

    @staticmethod
    def check(report, name, passed, details=None):
        report["checks"][name] = {
            "passed": bool(passed),
            "details": details,
        }

        if not passed:
            report["errors"].append(name)

    def create_report(self, model):
        return {
            "version": self.VERSION,
            "model": model,
            "mode": "read_only",
            "checks": {},
            "errors": [],
            "warnings": [],
            "training_started": False,
            "checkpoints_modified": False,
        }

    @staticmethod
    def finalize(report):
        report["passed"] = not report["errors"]

        report["status"] = (
            "passed"
            if report["passed"]
            else "failed"
        )

        return report

    def validate_memmap(
        self,
        source: Path,
        tokenizer_path: Path,
        directory: Path,
    ):
        metadata = json.loads(
            (directory / "meta.json").read_text(
                encoding="utf-8"
            )
        )

        tokenizer = Tokenizer.from_file(
            str(tokenizer_path)
        )

        bos = tokenizer.token_to_id("<BOS>")
        eos = tokenizer.token_to_id("<EOS>")

        if bos is None or eos is None:
            raise ValueError("Missing special tokens")

        dtype = str(metadata["dtype"])

        if "int32" in dtype:
            dtype = np.int32
        elif "int64" in dtype:
            dtype = np.int64
        else:
            raise ValueError("Unsupported memmap dtype")

        tokens = np.memmap(
            directory / "tokens.bin",
            dtype=dtype,
            mode="r",
        )

        cursor = 0
        documents = 0
        content_matches = True

        with source.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)

                ids = (
                    [bos]
                    + tokenizer.encode(row["text"]).ids
                    + [eos]
                )

                end = cursor + len(ids)

                if not np.array_equal(
                    tokens[cursor:end], ids
                ):
                    content_matches = False
                    break

                cursor = end
                documents += 1

        fingerprint = dataset_fingerprint(
            [source], tokenizer_path
        )

        return {
            "fingerprint": fingerprint,
            "metadata_matches": (
                metadata["fingerprint"] == fingerprint
            ),
            "content_matches": (
                content_matches
                and cursor == len(tokens)
                and cursor == metadata["num_tokens"]
                and documents == metadata["num_documents"]
            ),
            "tokens": len(tokens),
            "documents": documents,
        }

    def validate_llm(self):
        report = self.create_report("llm_v3")

        try:
            checkpoint_path = (
                ROOT / "models/llm_v3/interrupt.pt"
            )

            tokenizer_path = (
                ROOT / "models/llm_v3/tokenizer.json"
            )

            dataset_dir = ROOT / "datasets/llm_v3_hq"

            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )

            report["step"] = checkpoint["step"]

            self.check(
                report,
                "model_config",
                checkpoint["model_config"]
                == ModelConfig().to_dict(),
            )

            tokenizer = Tokenizer.from_file(
                str(tokenizer_path)
            )

            self.check(
                report,
                "vocabulary_size",
                tokenizer.get_vocab_size()
                == checkpoint["model_config"]["vocab_size"],
            )

            tok_fp = tokenizer_fingerprint(
                tokenizer_path
            )

            self.check(
                report,
                "tokenizer_fingerprint",
                tok_fp == checkpoint.get(
                    "tokenizer_fingerprint"
                ),
                tok_fp,
            )

            fingerprints = {}

            for split in ("train", "validation"):
                result = self.validate_memmap(
                    dataset_dir / f"{split}.jsonl",
                    tokenizer_path,
                    dataset_dir / "memmap" / split,
                )

                fingerprints[split] = result["fingerprint"]

                self.check(
                    report,
                    f"{split}_memmap",
                    result["metadata_matches"]
                    and result["content_matches"],
                    result,
                )

            combined = combine_fingerprints(
                fingerprints["train"],
                fingerprints["validation"],
                tok_fp,
            )

            self.check(
                report,
                "dataset_fingerprint",
                checkpoint.get("dataset_fingerprint")
                in (combined, fingerprints["train"]),
                {
                    "saved": checkpoint.get(
                        "dataset_fingerprint"
                    ),
                    "combined": combined,
                    "legacy": fingerprints["train"],
                },
            )

            self.check(
                report,
                "validation_fingerprint",
                checkpoint.get("val_fingerprint")
                == fingerprints["validation"],
            )

            optimizer = checkpoint["optimizer_state"]

            self.check(
                report,
                "optimizer_state_present",
                bool(optimizer.get("state"))
                and bool(optimizer.get("param_groups")),
            )

            model_state = checkpoint["model_state"]

            self.check(
                report,
                "finite_model_weights",
                bool(model_state) and all(
                    isinstance(value, torch.Tensor)
                    and torch.isfinite(value).all().item()
                    for value in model_state.values()
                ),
            )

            optimizer_tensors = [
                value
                for state in optimizer["state"].values()
                for value in state.values()
                if isinstance(value, torch.Tensor)
            ]

            self.check(
                report,
                "finite_optimizer_state",
                bool(optimizer_tensors) and all(
                    torch.isfinite(value).all().item()
                    for value in optimizer_tensors
                ),
            )

            rng = checkpoint.get("rng_state")

            self.check(
                report,
                "cpu_rng",
                isinstance(rng, torch.Tensor)
                and rng.dtype == torch.uint8
                and rng.numel() > 0,
            )

            cuda_rng = checkpoint.get("cuda_rng_state")

            self.check(
                report,
                "cuda_rng",
                isinstance(cuda_rng, (list, tuple))
                and bool(cuda_rng)
                and all(
                    isinstance(value, torch.Tensor)
                    and value.dtype == torch.uint8
                    and value.numel() > 0
                    for value in cuda_rng
                ),
            )

            report["warnings"].append(
                "Full optimizer parameter mapping and "
                "exact RNG restoration remain unverified."
            )

        except Exception as error:
            report["errors"].append(str(error))

        return self.finalize(report)

    def validate_qwen(self):
        report = self.create_report("qwen_lora_v2")

        try:
            from ai_engine.training_recovery.validator import (
                CheckpointValidator,
            )

            checkpoint = (
                ROOT
                / "models/qwen25_1_5b_lora_v2"
                / "checkpoint-1100"
            )

            dataset = (
                ROOT / "datasets/qwen_instruct_expanded"
            )

            validation = CheckpointValidator().validate(
                checkpoint
            )

            self.check(
                report,
                "checkpoint_integrity",
                validation.valid,
                validation.to_dict(),
            )

            self.check(
                report,
                "training_step",
                validation.step == 1100,
            )

            self.check(
                report,
                "training_target",
                validation.metadata.get("max_steps")
                == 1200,
            )

            self.check(
                report,
                "base_model",
                validation.metadata.get("model")
                == "Qwen/Qwen2.5-1.5B-Instruct",
            )

            self.check(
                report,
                "lora_rank",
                validation.metadata.get("lora_rank") == 16,
            )

            expected_counts = {
                "train": 6398,
                "validation": 801,
                "test": 801,
            }

            for split, expected in expected_counts.items():
                path = dataset / f"{split}.jsonl"

                count = 0
                valid_rows = True

                with path.open(encoding="utf-8") as file:
                    for line in file:
                        row = json.loads(line)

                        for key in ("instruction", "response"):
                            value = row.get(key)

                            if not isinstance(value, str):
                                valid_rows = False
                            elif not value.strip():
                                valid_rows = False

                        count += 1

                self.check(
                    report,
                    f"{split}_dataset",
                    valid_rows and count == expected,
                    {
                        "rows": count,
                        "expected": expected,
                        "sha256": self.sha256(path),
                    },
                )

            report["warnings"].append(
                "Historical dataset hashes and effective "
                "training arguments must be verified "
                "before resume."
            )

        except Exception as error:
            report["errors"].append(str(error))

        return self.finalize(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["qwen", "llm", "all"],
        default="all",
    )

    args = parser.parse_args()

    validator = TrainingCompatibilityValidator()

    reports = []

    if args.model in ("qwen", "all"):
        reports.append(validator.validate_qwen())

    if args.model in ("llm", "all"):
        reports.append(validator.validate_llm())

    print(json.dumps(
        reports,
        indent=2,
        ensure_ascii=False,
    ))

    raise SystemExit(
        0 if all(r["passed"] for r in reports) else 1
    )
