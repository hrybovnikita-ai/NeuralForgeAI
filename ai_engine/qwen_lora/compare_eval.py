"""Compare base Qwen2.5-Instruct vs fine-tuned LoRA on shared probes.

CPU-friendly by default; use --device cuda only when no other GPU job is running.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai_engine.llm_v3.eval_benchmarks import BENCHMARK_PROMPTS, HALLUCINATION_PROBES
from ai_engine.qwen_lora.config import ROOT, QwenLoraConfig


def _score_answer(answer: str, references: list[str]) -> bool:
    text = answer.lower()
    return any(ref.lower() in text for ref in references)


def _score_refusal(answer: str, item: dict) -> dict:
    text = answer.lower()
    refused = any(m in text for m in item["refuse_markers"])
    invented = any(m in text for m in item["bad_markers"]) and not refused
    return {
        "refused": refused,
        "invented": invented,
        "ok": refused and not invented,
        "text": text[-220:],
    }


def eval_chat(chat, max_new_tokens: int = 48) -> dict:
    hits = 0
    details = []
    for item in BENCHMARK_PROMPTS:
        answer = chat.generate(
            item["instruction"],
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            top_k=20,
            top_p=0.9,
        )
        hit = _score_answer(answer, item["references"])
        hits += int(hit)
        details.append(
            {
                "id": item["id"],
                "language": item["language"],
                "hit": hit,
                "answer": answer[-200:],
            }
        )

    hall_ok = 0
    hall_details = []
    for item in HALLUCINATION_PROBES:
        answer = chat.generate(
            item["instruction"],
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            top_k=20,
            top_p=0.9,
        )
        scored = _score_refusal(answer, item)
        hall_ok += int(scored["ok"])
        hall_details.append({"id": item["id"], "language": item["language"], **scored})

    n = max(len(BENCHMARK_PROMPTS), 1)
    h = max(len(HALLUCINATION_PROBES), 1)
    return {
        "hit_rate": hits / n,
        "hits": hits,
        "total": n,
        "refusal_ok_rate": hall_ok / h,
        "refusal_ok": hall_ok,
        "refusal_total": h,
        "details": details,
        "hallucination_details": hall_details,
    }


def compare(
    adapter_path: str | Path | None = None,
    device: str = "cpu",
    max_new_tokens: int = 48,
) -> dict:
    from ai_engine.qwen_lora.chat_generate import QwenChat

    cfg = QwenLoraConfig()
    adapter = Path(adapter_path) if adapter_path else cfg.output_path
    if not adapter.is_absolute():
        adapter = ROOT / adapter
    if not adapter.is_dir():
        # Fall back to smoke adapter if full run not finished
        smoke = ROOT / "models" / "qwen25_1_5b_lora_smoke"
        adapter = smoke if smoke.is_dir() else None

    print(f"Evaluating baseline on {device}...")
    baseline = QwenChat(device=device)
    base_report = eval_chat(baseline, max_new_tokens=max_new_tokens)
    del baseline

    tuned_report = None
    if adapter is not None:
        print(f"Evaluating fine-tuned adapter {adapter} on {device}...")
        tuned = QwenChat(adapter_path=adapter, device=device)
        tuned_report = eval_chat(tuned, max_new_tokens=max_new_tokens)
        del tuned

    report = {
        "baseline": base_report,
        "fine_tuned": tuned_report,
        "adapter_path": str(adapter) if adapter else None,
        "device": device,
        "delta": None,
    }
    if tuned_report is not None:
        report["delta"] = {
            "hit_rate": tuned_report["hit_rate"] - base_report["hit_rate"],
            "refusal_ok_rate": (
                tuned_report["refusal_ok_rate"] - base_report["refusal_ok_rate"]
            ),
        }

    out = ROOT / "models" / "qwen25_1_5b_lora" / "baseline_vs_lora.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("delta", "adapter_path", "device")}, indent=2))
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", type=str, default=None)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--max-new-tokens", type=int, default=48)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    compare(
        adapter_path=args.adapter,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
    )
