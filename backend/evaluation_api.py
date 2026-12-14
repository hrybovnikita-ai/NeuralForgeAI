"""Evaluation inspection only: HTTP requests never load or run a model."""
import json
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from ai_engine.qwen_lora.evaluation_v2 import REPORTS, preflight

router = APIRouter(prefix="/api/evaluations", tags=["Model Evaluation v2"])
REPORT_ID = re.compile(r"^[0-9]{8}T[0-9]{12}Z_[a-f0-9]{8}$")


def report_directory(request: Request) -> Path:
    return Path(getattr(request.app.state, "evaluation_reports_dir", REPORTS))


@router.get("/status")
def status():
    return {"version": 2, "inference_enabled": False, "device": "cpu",
            "message": "Report inspection only. Run the CLI after training completes."}


@router.get("/validation")
def validation():
    return preflight()


@router.get("/reports")
def reports(request: Request):
    items, unreadable = [], []
    directory = report_directory(request)
    for file in sorted(directory.glob("*.json"), reverse=True):
        if not REPORT_ID.fullmatch(file.stem) or file.is_symlink():
            continue
        try:
            report = json.loads(file.read_text(encoding="utf-8"))
            items.append({"id": file.stem, "created_at": report["created_at"],
                          "status": report["status"], "model_count": len(report["models"])})
        except (OSError, ValueError, KeyError, TypeError):
            unreadable.append(file.stem)
    return {"reports": items, "unreadable": unreadable}


@router.get("/reports/{report_id}")
def report(report_id: str, request: Request):
    if not REPORT_ID.fullmatch(report_id):
        raise HTTPException(422, "Invalid report ID")
    path = report_directory(request) / f"{report_id}.json"
    if path.is_symlink() or not path.is_file():
        raise HTTPException(404, "Evaluation report not found")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise HTTPException(422, "Evaluation report is unreadable") from error


@router.post("/runs")
def start_run():
    raise HTTPException(409, "HTTP inference is disabled to protect training. Use the CPU evaluation CLI after training completes.")
