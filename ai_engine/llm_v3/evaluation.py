from __future__ import annotations

import math
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from ai_engine.llm_v3.model import NeuralForgeLLMV3


@torch.no_grad()
def evaluate(
    model: NeuralForgeLLMV3,
    loader: DataLoader,
    device: torch.device,
    precision: str = "bf16",
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    batches = 0

    use_autocast = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16

    start = time.perf_counter()
    for batch_idx, (x, y) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
            out = model(x, labels=y)
            loss = out["loss"]

        tokens = y.numel()
        total_loss += float(loss.item()) * tokens
        total_tokens += tokens
        batches += 1

    elapsed = max(time.perf_counter() - start, 1e-8)
    mean_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(mean_loss, 20.0))

    metrics: dict[str, Any] = {
        "val_loss": mean_loss,
        "perplexity": ppl,
        "tokens_per_sec": total_tokens / elapsed,
        "eval_batches": float(batches),
        "eval_tokens": float(total_tokens),
    }

    if device.type == "cuda":
        metrics["vram_allocated_gb"] = torch.cuda.memory_allocated(device) / (1024**3)
        metrics["vram_reserved_gb"] = torch.cuda.memory_reserved(device) / (1024**3)

    model.train()
    return metrics
