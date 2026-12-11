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
        return {"active": False, "processes": []}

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
    try:
        import torch

        if not torch.cuda.is_available():
            return {"available": False}
        free, total = torch.cuda.mem_get_info(0)
        allocated = torch.cuda.memory_allocated(0)
        reserved = torch.cuda.memory_reserved(0)
        util = None
        try:
            import subprocess

            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=2,
            ).strip()
            parts = [p.strip() for p in out.split(",")]
            if len(parts) >= 3:
                util = float(parts[0])
        except Exception:
            util = None
        return {
            "available": True,
            "name": torch.cuda.get_device_name(0),
            "utilization_pct": util,
            "vram_free_gb": round(free / (1024**3), 3),
            "vram_total_gb": round(total / (1024**3), 3),
            "vram_allocated_gb": round(allocated / (1024**3), 3),
            "vram_reserved_gb": round(reserved / (1024**3), 3),
            "vram_used_pct": round(100.0 * (1.0 - free / max(total, 1)), 2),
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def list_checkpoints() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    patterns = [
        MODELS / "llm_v3" / "best.pt",
        MODELS / "llm_v3" / "last.pt",
        *sorted((MODELS).glob("llm_v3_sft*/best.pt")),
        *sorted((MODELS).glob("llm_v3_sft*/last.pt")),
        *sorted((MODELS).glob("llm_v3_smoke*/best.pt")),
        *sorted((MODELS).glob("qwen25_1_5b_lora*/adapter_config.json")),
        *sorted((MODELS).glob("qwen25_1_5b_lora*/train_summary.json")),
    ]
    seen: set[str] = set()
    for path in patterns:
        if not path.exists():
            continue
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        stat = path.stat()
        meta: dict[str, Any] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "absolute": str(path.resolve()),
            "size_mb": round(stat.st_size / (1024**2), 2),
            "modified": stat.st_mtime,
        }
        if path.suffix == ".pt":
            try:
                import torch

                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                meta.update(
                    {
                        "step": ckpt.get("step"),
                        "best_val_loss": ckpt.get("best_val_loss"),
                        "dataset_fingerprint": (ckpt.get("dataset_fingerprint") or "")[:16]
                        or None,
                        "tokenizer_fingerprint": (ckpt.get("tokenizer_fingerprint") or "")[
                            :16
                        ]
                        or None,
                    }
                )
            except Exception as exc:
                meta["load_error"] = str(exc)
        summary = path.parent / "train_summary.json"
        if not summary.exists():
            summary = path.parent / "sft_summary.json"
        if summary.exists():
            meta["summary"] = _read_json(summary)
        items.append(meta)
    items.sort(key=lambda x: x.get("modified") or 0, reverse=True)
    return items


def _history_from_live(live_path: Path) -> list[dict[str, Any]]:
    hist_path = live_path.with_name("live_history.jsonl")
    points: list[dict[str, Any]] = []
    if not hist_path.is_file():
        return points
    with open(hist_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                points.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return points[-300:]


def run_status(run_id: str = "llm_v3") -> dict[str, Any]:
    live = MODELS / run_id / "live_status.json"
    summary = _read_json(MODELS / run_id / "train_summary.json") or _read_json(
        MODELS / run_id / "sft_summary.json"
    )
    live_data = _read_json(live) or {}
    history = _history_from_live(live)
    active = detect_active_training()
    gpu = gpu_stats()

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
            "vram_gb": live_data.get("vram_gb") or gpu.get("vram_allocated_gb"),
            "gpu_utilization_pct": gpu.get("utilization_pct"),
        },
        "history": history,
        "can_start_gpu_job": not active["active"],
        "checkpoints": [
            c
            for c in list_checkpoints()
            if run_id in c["path"] or c["path"].startswith(f"models/{run_id}")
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
    runs = []
    for name in ("llm_v3", "llm_v3_sft", "llm_v3_sft_smoke", "llm_v3_smoke", "qwen25_1_5b_lora"):
        path = MODELS / name
        if path.exists() or (MODELS / "llm_v3").exists():
            if name.startswith("qwen") and not any(MODELS.glob("qwen25*")):
                continue
            if not path.exists() and name != "llm_v3":
                continue
            runs.append(run_status(name if path.exists() else "llm_v3"))
    # de-dupe by run_id
    unique = {r["run_id"]: r for r in runs}
    active = detect_active_training()
    return {
        "gpu": gpu_stats(),
        "active_training": active,
        "can_start_gpu_job": not active["active"],
        "runs": list(unique.values()),
        "checkpoints": list_checkpoints()[:20],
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
