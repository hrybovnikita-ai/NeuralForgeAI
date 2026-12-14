"""
NeuralForge AI — Training Monitor API.

Version: 1.0.0
Mode: Read-only monitoring.
"""

from __future__ import annotations
import re
from fastapi import APIRouter, HTTPException, Query
from ai_engine.training_monitor.service import (
    TrainingMonitorService,
)


router = APIRouter(
    prefix="/api/training-monitor",
    tags=["Training Monitor"],
)

DEFAULT_MODEL = "qwen25_1_5b_lora_v2"

service = TrainingMonitorService()


# ==========================
# MODEL NAME VALIDATION
# ==========================


def validate_model_name(model_name: str) -> str:
    if not re.fullmatch(
        r"[a-zA-Z0-9_-]{1,128}",
        model_name,
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid model name",
        )

    return model_name


# ==========================
# HEALTH STATUS
# ==========================


@router.get("/status")
def monitor_status():

    return service.health()


# ==========================
# PROCESS MONITOR
# ==========================


@router.get("/processes")
def monitor_processes():

    return service.get_processes()


# ==========================
# GPU MONITOR
# ==========================


@router.get("/gpu")
def monitor_gpu():

    return service.get_gpu()


# ==========================
# AVAILABLE MODELS
# ==========================


@router.get("/models")
def monitor_models():
    return service.get_models()


# ==========================
# TRAINING METRICS
# ==========================


@router.get("/metrics/{model_name}")
def monitor_metrics(model_name: str):

    model_name = validate_model_name(
        model_name,
    )

    return service.get_metrics(
        model_name,
    )


# ==========================
# ETA CALCULATOR
# ==========================


@router.get("/eta/{model_name}")
def monitor_eta(model_name: str):
    model_name = validate_model_name(
        model_name,
    )

    return service.get_eta(
        model_name,
    )


# ==========================
# MODEL SUMMARY
# ==========================


@router.get("/model/{model_name}")
def monitor_model(model_name: str):
    model_name = validate_model_name(
        model_name,
    )

    return service.get_model(
        model_name,
    )


# ==========================
# FULL MONITOR SUMMARY
# ==========================


@router.get("/summary")
def monitor_summary(
    model_name: str = Query(
        default=DEFAULT_MODEL,
        min_length=1,
        max_length=128,
    ),
):

    model_name = validate_model_name(
        model_name,
    )

    return service.summary(
        model_name,
    )
