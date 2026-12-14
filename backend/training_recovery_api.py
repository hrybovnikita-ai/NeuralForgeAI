from __future__ import annotations
from dataclasses import asdict
from typing import Literal
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ai_engine.training_recovery import (
    CheckpointManager,
    CheckpointValidator,
    TrainingRecovery,
    SessionManager,
)


router = APIRouter(
    prefix="/api/training-recovery",
    tags=["Training Recovery"],
)


class RecoveryRequest(BaseModel):
    model: Literal["qwen", "llm"]
    target_steps: int = Field(
        ge=1,
        le=1_000_000,
    )


class ValidationRequest(BaseModel):
    model_name: str
    checkpoint_name: str


@router.get("/status")
def recovery_status():
    return {
        "status": "online",
        "version": "1.0.0",
        "mode": "dry_run",
        "automatic_resume": False,
        "external_process_detection": False,
    }


@router.get("/checkpoints")
def list_checkpoints():
    manager = CheckpointManager()
    return manager.summary()


@router.get("/checkpoints/{model_name}/latest")
def latest_checkpoint(model_name: str):
    manager = CheckpointManager()

    checkpoint = manager.latest_checkpoint(
        model_name
    )

    if checkpoint is None:
        raise HTTPException(
            status_code=404,
            detail="Checkpoint not found",
        )

    return asdict(checkpoint)


@router.post("/validate")
def validate_checkpoint(
    payload: ValidationRequest,
):
    from pathlib import Path

    manager = CheckpointManager()
    root = Path(manager.models_dir).resolve()

    for checkpoint in manager.discover():
        path = Path(checkpoint.path)

        if (
            checkpoint.model_name
            == payload.model_name
            and path.name
            == payload.checkpoint_name
        ):
            resolved = path.resolve()

            if not resolved.is_relative_to(root):
                raise HTTPException(
                    status_code=400,
                    detail="Invalid checkpoint path",
                )

            result = CheckpointValidator().validate(
                resolved
            )

            return asdict(result)

    raise HTTPException(
        status_code=404,
        detail="Checkpoint not found",
    )


@router.post("/plan")
def create_recovery_plan(
    payload: RecoveryRequest,
):
    recovery = TrainingRecovery()

    try:
        if payload.model == "qwen":
            plan = recovery.prepare_qwen(
                target_steps=payload.target_steps
            )
        else:
            plan = recovery.prepare_llm(
                target_steps=payload.target_steps
            )

        return {
            **asdict(plan),
            "dry_run": True,
            "training_started": False,
        }

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except (ValueError, RuntimeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc


@router.get("/sessions")
def training_sessions():
    return SessionManager().summary()


@router.get("/sessions/active")
def active_training_session():
    session = SessionManager().active_session()

    return {
        "active": session is not None,
        "session": session,
        "external_processes_checked": False,
    }


@router.get("/sessions/{session_id}")
def get_training_session(session_id: str):
    session = SessionManager().get_session(
        session_id
    )

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Session not found",
        )

    return session
