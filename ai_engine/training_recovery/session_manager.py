from __future__ import annotations

import argparse
import json
import sqlite3
import uuid

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DB = (
    ROOT / "reports" / "training_recovery" / "sessions.sqlite3"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionManager:

    FINAL_STATUSES = {
        "completed",
        "failed",
        "interrupted",
    }

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialize()

    @contextmanager
    def connection(self):

        connection = sqlite3.connect(
            self.db_path,
            timeout=15,
        )

        connection.row_factory = sqlite3.Row

        try:
            yield connection
            connection.commit()

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

    def initialize(self):
        with self.connection() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    checkpoint TEXT,
                    status TEXT NOT NULL,
                    pid INTEGER,
                    current_step INTEGER NOT NULL,
                    target_steps INTEGER NOT NULL,
                    started_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    finished_at TEXT,
                    error TEXT
                )
            """)

            db.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS
                    one_running_session
                ON sessions(status)
                WHERE status = 'running'
            """)

    def start_session(
        self,
        model_name: str,
        target_steps: int,
        current_step: int = 0,
        checkpoint: str | None = None,
        pid: int | None = None,
    ) -> str:

        if not model_name.strip():
            raise ValueError("Model name is required")

        if not 0 <= current_step < target_steps:
            raise ValueError("Invalid training steps")

        if pid is not None and pid <= 0:
            raise ValueError("Invalid process ID")

        session_id = uuid.uuid4().hex
        timestamp = utc_now()

        with self.connection() as db:

            db.execute("BEGIN IMMEDIATE")

            active = db.execute("""
                SELECT id, model_name
                FROM sessions
                WHERE status = 'running'
            """).fetchone()

            if active is not None:
                raise RuntimeError(
                    f"Training already registered: "
                    f"{active['model_name']}"
                )

            db.execute("""
                INSERT INTO sessions (
                    id,
                    model_name,
                    checkpoint,
                    status,
                    pid,
                    current_step,
                    target_steps,
                    started_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session_id,
                model_name,
                checkpoint,
                "running",
                pid,
                current_step,
                target_steps,
                timestamp,
                timestamp,
            ))

        return session_id

    def update_progress(
        self,
        session_id: str,
        current_step: int,
    ) -> None:

        with self.connection() as db:

            db.execute("BEGIN IMMEDIATE")

            session = db.execute("""
                SELECT *
                FROM sessions
                WHERE id = ?
            """, (session_id,)).fetchone()

            if session is None:
                raise KeyError("Session not found")

            if session["status"] != "running":
                raise RuntimeError("Session is not running")

            if not (
                session["current_step"]
                <= current_step
                <= session["target_steps"]
            ):
                raise ValueError("Invalid progress")

            db.execute("""
                UPDATE sessions
                SET current_step = ?,
                    updated_at = ?
                WHERE id = ?
            """, (
                current_step,
                utc_now(),
                session_id,
            ))

    def finish_session(
        self,
        session_id: str,
        status: str = "completed",
        error: str | None = None,
    ) -> None:

        if status not in self.FINAL_STATUSES:
            raise ValueError("Invalid final status")

        timestamp = utc_now()

        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            session = db.execute("""
                SELECT *
                FROM sessions
                WHERE id = ?
            """, (session_id,)).fetchone()

            if session is None:
                raise KeyError("Session not found")

            if session["status"] != "running":
                raise RuntimeError("Session is not running")

            if (
                status == "completed"
                and session["current_step"]
                != session["target_steps"]
            ):
                raise ValueError(
                    "Training target has not been reached"
                )

            db.execute("""
                UPDATE sessions
                SET status = ?,
                    error = ?,
                    finished_at = ?,
                    updated_at = ?
                WHERE id = ?
            """, (
                status,
                error,
                timestamp,
                timestamp,
                session_id,
            ))

    @staticmethod
    def serialize(row: sqlite3.Row) -> dict:

        result = dict(row)

        result["progress"] = round(
            result["current_step"]
            / result["target_steps"] * 100,
            2,
        )

        result["remaining_steps"] = (
            result["target_steps"]
            - result["current_step"]
        )

        return result

    def get_session(
        self,
        session_id: str,
    ) -> dict | None:
        with self.connection() as db:
            row = db.execute("""
                SELECT *
                FROM sessions
                WHERE id = ?
            """, (session_id,)).fetchone()

        return self.serialize(row) if row else None

    def active_session(self) -> dict | None:
        with self.connection() as db:
            row = db.execute("""
                SELECT *
                FROM sessions
                WHERE status = 'running'
                LIMIT 1
            """).fetchone()

        return self.serialize(row) if row else None

    def history(self) -> list[dict]:
        with self.connection() as db:
            rows = db.execute("""
                SELECT *
                FROM sessions
                ORDER BY started_at DESC
            """).fetchall()

        return [
            self.serialize(row)
            for row in rows
        ]

    def summary(self) -> dict:
        sessions = self.history()
        return {
            "total_sessions": len(sessions),
            "running": sum(
                s["status"] == "running"
                for s in sessions
            ),
            "completed": sum(
                s["status"] == "completed"
                for s in sessions
            ),
            "failed": sum(
                s["status"] == "failed"
                for s in sessions
            ),
            "interrupted": sum(
                s["status"] == "interrupted"
                for s in sessions
            ),
            "sessions": sessions,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NeuralForge Session Manager"
    )

    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB),
    )

    args = parser.parse_args()
    manager = SessionManager(args.db)

    print(json.dumps(
        manager.summary(),
        indent=2,
        ensure_ascii=False,
    ))
