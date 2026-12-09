from __future__ import annotations

import copy
import logging
import threading
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from ai_engine.service import MLEngine

logger = logging.getLogger(__name__)


class TrainingJobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def submit(self, engine: MLEngine, options: dict[str, Any]) -> dict[str, Any]:
        job_id = uuid4().hex
        job = {
            "id": job_id,
            "status": "queued",
            "stage": "queued",
            "progress": 0,
            "message": "Training job queued",
            "metrics": None,
            "history": [],
            "result": None,
            "error": None,
            "checkpoint_available": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._jobs[job_id] = job
        worker = threading.Thread(
            target=self._execute,
            args=(job_id, engine, options),
            name=f"neuralforge-training-{job_id[:8]}",
            daemon=True,
        )
        worker.start()
        return self.get(job_id)

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            return copy.deepcopy(job)

    def _execute(
        self, job_id: str, engine: MLEngine, options: dict[str, Any]
    ) -> None:
        self._update(job_id, status="running", stage="preparing", message="Preparing dataset")

        def report(event: dict[str, Any]) -> None:
            changes = {
                key: value
                for key, value in event.items()
                if key in {"stage", "progress", "message"}
            }
            if isinstance(event.get("metrics"), dict):
                metrics = {
                    key: float(value)
                    for key, value in event["metrics"].items()
                    if isinstance(value, (int, float))
                }
                changes["metrics"] = metrics
                with self._lock:
                    job = self._jobs[job_id]
                    job["history"].append(
                        {
                            "step": event.get("epoch", event.get("completed_trials", len(job["history"]) + 1)),
                            **metrics,
                        }
                    )
                    job["history"] = job["history"][-500:]
            self._update(job_id, **changes)

        try:
            result = engine.train(**options, progress_callback=report)
        except ValueError as exc:
            logger.info("Training job %s rejected: %s", job_id, exc)
            self._update(job_id, status="failed", stage="failed", error=str(exc))
        except Exception:
            logger.exception("Training job %s failed", job_id)
            self._update(
                job_id,
                status="failed",
                stage="failed",
                error="Training failed; see server logs.",
            )
        else:
            self._update(
                job_id,
                status="completed",
                stage="completed",
                progress=100,
                message="Training and evaluation complete",
                result=result,
                checkpoint_available=bool(result.get("checkpoint_available")),
            )

    def _update(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            self._jobs[job_id].update(changes)
