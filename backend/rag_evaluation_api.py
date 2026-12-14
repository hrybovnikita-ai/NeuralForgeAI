import json
import re

from pathlib import Path
from threading import Lock

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ai_engine.rag_evaluation.evaluator import run_evaluation


router = APIRouter(
    prefix="/api/rag-evaluation",
    tags=["RAG Evaluation"],
)

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "rag_evaluation"

evaluation_lock = Lock()


class EvaluationRequest(BaseModel):
    top_k: int = Field(default=3, ge=1, le=20)


@router.post("/run")
def evaluate(payload: EvaluationRequest):
    if not evaluation_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Evaluation is already running",
        )

    try:
        return run_evaluation(top_k=payload.top_k)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    finally:
        evaluation_lock.release()


@router.get("/reports")
def list_reports():
    reports = []

    for path in sorted(
        REPORT_DIR.glob("rag_eval_*.json"),
        reverse=True,
    ):
        try:
            data = json.loads(
                path.read_text(encoding="utf-8")
            )

            reports.append({
                "id": path.stem,
                "created_at": data["created_at"],
                "top_k": data["top_k"],
                "summary": data["summary"],
            })

        except (OSError, ValueError, KeyError):
            continue

    return {
        "total": len(reports),
        "reports": reports,
    }


@router.get("/reports/{report_id}")
def get_report(report_id: str):
    if not re.fullmatch(
        r"rag_eval_\d{8}_\d{6}_\d{6}",
        report_id,
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid report ID",
        )

    path = REPORT_DIR / f"{report_id}.json"

    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Report not found",
        )

    return json.loads(
        path.read_text(encoding="utf-8")
    )
