"""Live LLM training monitor for Training Studio (local, no paid APIs)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RUNS = ROOT / "runs"

TRAINING_MARKERS = (
    "-m ai_engine.llm_v3.training",
    "-m ai_engine.llm_v3.sft_training",
    "-m ai_engine.llm_v3.pipeline",
    "-m ai_engine.qwen_lora.train",
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def detect_active_training() -> dict[str, Any]:
    try:
        import psutil
    except ImportError:
        return {"active": False, "unknown": True, "processes": []}

    processes = []
    for proc in psutil.process_iter(["pid", "cmdline", "create_time"]):
        try:
            cmd = " ".join(proc.info.get("cmdline") or [])
        except (psutil.Error, TypeError):
            continue
        if any(marker in cmd for marker in TRAINING_MARKERS) and " -c " not in f" {cmd} ":
            kind = "unknown"
            if "qwen_lora" in cmd:
                kind = "qwen_lora"
            elif "sft" in cmd:
                kind = "llm_v3_sft"
            elif "llm_v3" in cmd:
                kind = "llm_v3_pretrain"
            processes.append(
                {
                    "pid": proc.info["pid"],
                    "kind": kind,
                    "cmdline": cmd[:220],
                    "started_at": proc.info.get("create_time"),
                }
            )
    return {"active": bool(processes), "processes": processes}


def gpu_stats() -> dict[str, Any]:
    import csv
    import subprocess

    try:
        output = subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
        ], text=True, timeout=2, stderr=subprocess.DEVNULL)
        devices = []
        for name, util, used, total, temp in csv.reader(output.splitlines(), skipinitialspace=True):
            memory = float(total)
            occupied = float(used)
            devices.append({
                "name": name, "utilization_pct": int(util) if util.isdigit() else None,
                "temperature_c": int(temp) if temp.isdigit() else None,
                "vram_used_gb": round(occupied / 1024, 2),
                "vram_free_gb": round((memory - occupied) / 1024, 2),
                "vram_total_gb": round(memory / 1024, 2),
                "vram_used_pct": round(100 * occupied / max(memory, 1), 1),
            })
        if devices:
            return {"available": True, **devices[0], "devices": devices}
    except (OSError, subprocess.SubprocessError, ValueError, csv.Error):
        pass
    return {"available": False, "devices": []}


def list_checkpoints() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    patterns = [
        *MODELS.glob("llm_v3*/*.pt"),
        *MODELS.glob("qwen25*/adapter_model.*"),
        *MODELS.glob("qwen25*/checkpoint-*/adapter_model.*"),
    ]
    seen: set[str] = set()
    for path in patterns:
        if not path.exists():
            continue
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        try:
            stat = path.stat()
        except OSError:
            continue
        meta: dict[str, Any] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "absolute": str(path.resolve()),
            "size_mb": round(stat.st_size / (1024**2), 2),
            "modified": stat.st_mtime,
        }
        state = _read_json(path.parent / "trainer_state.json")
        if state:
            meta["step"] = state.get("global_step")
        summary = path.parent / "train_summary.json"
        if not summary.exists():
            summary = path.parent / "sft_summary.json"
        if summary.exists():
            info = _read_json(summary) or {}
            meta["summary"] = info
            for key in ("dataset_fingerprint", "tokenizer_fingerprint"):
                meta[key] = (info.get(key) or "")[:16] or None
            if path.name == "best.pt":
                meta["best_val_loss"] = info.get("best_val_loss")
                meta["step"] = info.get("best_step")
        items.append(meta)
    items.sort(key=lambda x: x.get("modified") or 0, reverse=True)
    return items


def _history_from_live(live_path: Path) -> list[dict[str, Any]]:
    hist_path = live_path.with_name("live_history.jsonl")
    points: list[dict[str, Any]] = []
    if not hist_path.is_file():
        return points
    with hist_path.open("rb") as f:
        f.seek(max(0, hist_path.stat().st_size - 262144))
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                points.append(json.loads(line))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
    return points[-300:]


def run_status(run_id: str = "llm_v3", *, snapshot=None) -> dict[str, Any]:
    live = MODELS / run_id / "live_status.json"
    summary = _read_json(MODELS / run_id / "train_summary.json") or _read_json(
        MODELS / run_id / "sft_summary.json"
    )
    live_data = _read_json(live) or {}
    history = _history_from_live(live)
    active, gpu, checkpoints = snapshot or (detect_active_training(), gpu_stats(), list_checkpoints())
    if run_id.startswith("qwen"):
        states = sorted((MODELS / run_id).glob("checkpoint-*/trainer_state.json"),
                        key=lambda p: int(p.parent.name[11:]) if p.parent.name[11:].isdigit() else -1)
        for path in reversed(states):
            state = _read_json(path)
            if state:
                history = [dict(row, train_loss=row.get("loss"), val_loss=row.get("eval_loss"))
                           for row in state.get("log_history", [])[-300:]]
                live_data = {**(history[-1] if history else {}), "step": state.get("global_step"),
                             "max_steps": state.get("max_steps")}
                break

    step = live_data.get("step") or (summary or {}).get("steps")
    max_steps = live_data.get("max_steps")
    progress = None
    if step is not None and max_steps:
        progress = min(1.0, float(step) / float(max_steps))

    loss = live_data.get("train_loss")
    val_loss = live_data.get("val_loss") or (summary or {}).get("best_val_loss")
    ppl = live_data.get("perplexity")
    if ppl is None and isinstance(val_loss, (int, float)):
        ppl = math.exp(min(float(val_loss), 20.0))

    return {
        "run_id": run_id,
        "updated_at": time.time(),
        "active_training": active,
        "gpu": gpu,
        "live": live_data,
        "summary": summary,
        "metrics": {
            "step": step,
            "max_steps": max_steps,
            "progress": progress,
            "train_loss": loss,
            "val_loss": val_loss,
            "perplexity": ppl,
            "tokens_per_sec": live_data.get("tokens_per_sec"),
            "eta_sec": live_data.get("eta_sec"),
            "eta_human": live_data.get("eta_human"),
            "vram_gb": live_data.get("vram_gb") or gpu.get("vram_used_gb"),
            "gpu_utilization_pct": gpu.get("utilization_pct"),
        },
        "history": history,
        "can_start_gpu_job": gpu["available"] and not active["active"] and not active.get("unknown") and gpu["vram_used_pct"] < 90,
        "checkpoints": [
            c
            for c in checkpoints
            if c["path"].startswith(f"models/{run_id}/")
        ][:12],
    }


def write_live_status(run_dir: Path | str, payload: dict[str, Any]) -> None:
    """Called from training loops to publish dashboard metrics."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {**payload, "updated_at": time.time()}
    (run_dir / "live_status.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    hist = {
        "step": payload.get("step"),
        "train_loss": payload.get("train_loss"),
        "val_loss": payload.get("val_loss"),
        "perplexity": payload.get("perplexity"),
        "tokens_per_sec": payload.get("tokens_per_sec"),
        "vram_gb": payload.get("vram_gb"),
        "t": payload["updated_at"],
    }
    with open(run_dir / "live_history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(hist) + "\n")


def dashboard_snapshot() -> dict[str, Any]:
    active, gpu, checkpoints = detect_active_training(), gpu_stats(), list_checkpoints()
    runs = [run_status(path.name, snapshot=(active, gpu, checkpoints))
            for path in sorted(MODELS.glob("*"))
            if path.is_dir() and path.name.startswith(("llm_v3", "qwen25_"))]
    return {
        "gpu": gpu,
        "active_training": active,
        "can_start_gpu_job": gpu["available"] and not active["active"] and not active.get("unknown") and gpu["vram_used_pct"] < 90,
        "runs": runs,
        "checkpoints": checkpoints[:20],
        "corpus": _corpus_quality_brief(),
    }


def _corpus_quality_brief() -> dict[str, Any]:
    hq = ROOT / "datasets" / "llm_v3_hq" / "corpus_summary.json"
    base = ROOT / "datasets" / "llm_v3"
    summary = _read_json(hq) or {}
    train = base / "train.jsonl"
    val = base / "validation.jsonl"
    return {
        "hq_summary": summary,
        "base_train_exists": train.exists(),
        "base_val_exists": val.exists(),
        "hq_train_exists": (ROOT / "datasets" / "llm_v3_hq" / "train.jsonl").exists(),
        "licenses": str(ROOT / "datasets" / "llm_v3_hq" / "licenses.json")
        if (ROOT / "datasets" / "llm_v3_hq" / "licenses.json").exists()
        else None,
    }
