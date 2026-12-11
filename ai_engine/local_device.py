"""Shared local inference device selection.

Avoids contending with an active NeuralForge LLM v3 training job on the GPU.
"""

from __future__ import annotations

import os
from functools import lru_cache


TRAINING_MARKERS = (
    "llm_v3.training",
    "ai_engine.llm_v3.training",
    "ai_engine.llm_v3.sft_training",
    "ai_engine.qwen_lora.train",
)


@lru_cache(maxsize=1)
def _training_active_cached() -> bool:
    return detect_gpu_training()


def detect_gpu_training() -> bool:
    try:
        import psutil  # type: ignore
    except ImportError:
        psutil = None

    markers = TRAINING_MARKERS
    if psutil is not None:
        for proc in psutil.process_iter(attrs=["cmdline"]):
            try:
                cmd = " ".join(proc.info.get("cmdline") or [])
            except (psutil.Error, TypeError):
                continue
            if any(marker in cmd for marker in markers):
                return True
        return False

    # Fallback without psutil: scan via WMI/CIM is heavy; assume busy if env set.
    return os.environ.get("NEURALFORGE_GPU_BUSY", "").strip() in {"1", "true", "yes"}


def pick_local_device(prefer: str = "auto") -> str:
    """Return 'cuda' or 'cpu' for local chat/RAG generation."""
    prefer = (prefer or "auto").lower()
    if prefer == "cpu":
        return "cpu"
    if prefer == "cuda":
        return "cuda"

    env = os.environ.get("NEURALFORGE_LOCAL_DEVICE", "").strip().lower()
    if env in {"cpu", "cuda"}:
        return env

    try:
        import torch
    except ImportError:
        return "cpu"

    if not torch.cuda.is_available():
        return "cpu"

    # Refresh training detection each call (clear cache if needed)
    _training_active_cached.cache_clear()
    if detect_gpu_training():
        return "cpu"

    try:
        free_bytes, _total = torch.cuda.mem_get_info()
        free_gb = free_bytes / (1024**3)
        if free_gb < 2.0:
            return "cpu"
    except Exception:
        return "cpu"

    return "cuda"
