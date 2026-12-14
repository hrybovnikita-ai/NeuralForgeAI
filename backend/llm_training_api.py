from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ai_engine.llm_training_monitor import (
    dashboard_snapshot,
    detect_active_training,
    gpu_stats,
    list_checkpoints,
    run_status,
)
from ai_engine.llm_v3.integrity import verify_checkpoint_compatibility, verify_tokenizer_specials
from ai_engine.llm_v3.dataset import MODEL_DIR, ROOT

router = APIRouter(prefix="/api/llm-training", tags=["LLM Training"])


@router.get("/registry")
def registry() -> list[dict]:
    from ai_engine.registry import discover

    return discover(ROOT / "models")


@router.get("/dashboard")
def dashboard() -> dict:
    return dashboard_snapshot()


@router.get("/status")
def status(run_id: str = "llm_v3") -> dict:
    if not run_id.isidentifier():
        raise HTTPException(status_code=400, detail="Invalid run name")
    return run_status(run_id)


@router.get("/gpu")
def gpu() -> dict:
    return gpu_stats()


@router.get("/active")
def active() -> dict:
    return detect_active_training()


@router.get("/checkpoints")
def checkpoints() -> list[dict]:
    return list_checkpoints()


@router.get("/verify")
def verify(checkpoint: str = "models/llm_v3/best.pt") -> dict:
    from pathlib import Path

    path = Path(checkpoint)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if not path.is_relative_to((ROOT / "models").resolve()) or path.suffix != ".pt":
        raise HTTPException(status_code=400, detail="Expected a local .pt checkpoint")
    try:
        return {
            "tokenizer": verify_tokenizer_specials(MODEL_DIR / "tokenizer.json"),
            "checkpoint": verify_checkpoint_compatibility(path, strict=False),
            "active_training": detect_active_training(),
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
