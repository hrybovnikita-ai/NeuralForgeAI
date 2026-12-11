"""Verify Qwen2.5-1.5B LoRA settings against RTX 4060 Ti 8GB without training."""

from __future__ import annotations

import argparse
import json

import torch

from ai_engine.qwen_lora.config import QwenLoraConfig


def bitsandbytes_available() -> bool:
    try:
        import bitsandbytes  # noqa: F401

        return True
    except Exception:
        return False


def estimate_vram_gb(cfg: QwenLoraConfig) -> dict:
    # Rough heuristic for 1.5B bf16 weights (~3GB) + LoRA + activations
    base_bf16 = 1.5 * 2.0  # params(B) * 2 bytes
    activations = (cfg.max_seq_len / 1024.0) * cfg.per_device_train_batch_size * 1.5
    lora = 0.2
    grad_ckpt_factor = 0.55 if cfg.gradient_checkpointing else 1.0
    total = (base_bf16 + activations * grad_ckpt_factor + lora) * 1.15
    if cfg.use_qlora:
        total = total * 0.45 + 0.8  # 4-bit base + overhead
    return {
        "estimated_train_vram_gb": round(total, 2),
        "budget_gb": 8.0,
        "fits_8gb": total < 7.5,
    }


def verify(device: str = "cuda") -> dict:
    cfg = QwenLoraConfig()
    report = {
        "model_id": cfg.model_id,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "bf16_supported": bool(
            torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        ),
        "bitsandbytes": bitsandbytes_available(),
        "notes": [
            "use_kernels=False required on Windows (triton/liger hub kernels unavailable)",
            "bf16 LoRA estimated ~4.6GB; optional --qlora if bitsandbytes is installed",
            "gradient_checkpointing uses use_reentrant=False for stability",
        ],
        "recommended": {
            "batch_size": cfg.per_device_train_batch_size,
            "grad_accum": cfg.gradient_accumulation_steps,
            "max_seq_len": cfg.max_seq_len,
            "lora_r": cfg.lora_r,
            "gradient_checkpointing": cfg.gradient_checkpointing,
            "bf16": cfg.bf16,
            "qlora_optional": True,
            "use_kernels": False,
        },
        "vram": estimate_vram_gb(cfg),
    }
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        report["gpu_free_gb"] = round(free / (1024**3), 2)
        report["gpu_total_gb"] = round(total / (1024**3), 2)
        report["safe_to_start_now"] = free / (1024**3) >= 4.0
    print(json.dumps(report, indent=2))
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


if __name__ == "__main__":
    verify(device=parse_args().device)
