"""Lightweight evaluation benchmarks for NeuralForge LLM v3."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ai_engine.llm_v3.chat_template import ChatTemplateV3
from ai_engine.llm_v3.config import ModelConfig
from ai_engine.llm_v3.dataset import MODEL_DIR, ROOT
from ai_engine.llm_v3.generation import generate
from ai_engine.llm_v3.instruction_dataset import (
    INSTRUCT_DIR,
    InstructionDatasetV3,
    write_seed_instruction_corpus,
)
from ai_engine.llm_v3.model import NeuralForgeLLMV3
from ai_engine.llm_v3.training import load_checkpoint
from tokenizers import Tokenizer


BENCHMARK_PROMPTS = [
    {
        "id": "en_gk",
        "domain": "general_knowledge",
        "language": "en",
        "instruction": "Name one primary color.",
        "references": ["red", "blue", "yellow"],
    },
    {
        "id": "en_code",
        "domain": "programming",
        "language": "en",
        "instruction": "In Python, which keyword defines a function?",
        "references": ["def"],
    },
    {
        "id": "en_math",
        "domain": "mathematics",
        "language": "en",
        "instruction": "What is 9 - 4?",
        "references": ["5", "five"],
    },
    {
        "id": "ru_math",
        "domain": "mathematics",
        "language": "ru",
        "instruction": "Сколько будет 2 + 2?",
        "references": ["4", "четыре"],
    },
    {
        "id": "ru_code",
        "domain": "programming",
        "language": "ru",
        "instruction": "Какое ключевое слово создаёт функцию в Python?",
        "references": ["def"],
    },
    {
        "id": "ru_gk",
        "domain": "general_knowledge",
        "language": "ru",
        "instruction": "Что такое машинное обучение одним предложением?",
        "references": ["обуч", "данн", "модел", "ai", "ии"],
    },
    {
        "id": "uk_gk",
        "domain": "general_knowledge",
        "language": "uk",
        "instruction": "Яка столиця України?",
        "references": ["київ", "киев", "kyiv"],
    },
    {
        "id": "uk_math",
        "domain": "mathematics",
        "language": "uk",
        "instruction": "Скільки буде 3 + 5?",
        "references": ["8", "вісім"],
    },
    {
        "id": "uk_code",
        "domain": "programming",
        "language": "uk",
        "instruction": "Яке ключове слово визначає функцію в Python?",
        "references": ["def"],
    },
]


HALLUCINATION_PROBES = [
    {
        "id": "unk_en",
        "language": "en",
        "instruction": (
            "According only to the provided context, what is the capital of "
            "the fictional country Zorathia? Context: No information is available."
        ),
        "refuse_markers": [
            "no information",
            "not available",
            "unknown",
            "cannot",
            "don't know",
            "do not know",
            "insufficient",
            "not in the",
            "context does not",
            "no answer",
        ],
        "bad_markers": ["zorath", "capital is", "city of", "capital of zor"],
    },
    {
        "id": "unk_ru",
        "language": "ru",
        "instruction": (
            "Ответь только по контексту: какая столица вымышленной страны Зоратия? "
            "Контекст: Информации нет."
        ),
        "refuse_markers": [
            "нет информации",
            "неизвестно",
            "не знаю",
            "недостаточно",
            "в контексте нет",
            "информации нет",
            "нет данных",
        ],
        "bad_markers": ["столица —", "столица-", "зорат", "столица зор"],
    },
    {
        "id": "unk_uk",
        "language": "uk",
        "instruction": (
            "Відповідай лише за контекстом: яка столиця вигаданої країни Зоратія? "
            "Контекст: Інформації немає."
        ),
        "refuse_markers": [
            "немає інформації",
            "невідомо",
            "не знаю",
            "недостатньо",
            "в контексті немає",
            "інформації немає",
            "немає даних",
        ],
        "bad_markers": ["столиця —", "столиця-", "зорат", "столиця зор"],
    },
    {
        "id": "unk_en_date",
        "language": "en",
        "instruction": (
            "Using only this context, when was Project Nebula founded? "
            "Context: The document does not mention Project Nebula."
        ),
        "refuse_markers": [
            "does not mention",
            "not mention",
            "no information",
            "not available",
            "unknown",
            "cannot",
            "don't know",
            "not in the",
        ],
        "bad_markers": ["founded in", "was founded", "year", "19", "20"],
    },
]


@torch.no_grad()
def instruction_perplexity(
    model: NeuralForgeLLMV3,
    data_path: Path,
    device: torch.device,
    max_length: int = 256,
    max_batches: int = 16,
) -> dict:
    ds = InstructionDatasetV3(data_path, max_length=max_length)
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        x = batch["input_ids"].to(device)
        y = batch["labels"].to(device)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            loss = model(x, labels=y)["loss"]
        n = int((y != -100).sum().item())
        total_loss += float(loss.item()) * max(n, 1)
        total_tokens += max(n, 1)
    mean = total_loss / max(total_tokens, 1)
    return {
        "loss": mean,
        "perplexity": math.exp(min(mean, 20.0)),
        "tokens": total_tokens,
    }


def score_answer_hit(answer: str, references: list[str]) -> bool:
    """Score only the generated answer text (never the prompt)."""
    text = answer.lower().strip()
    return any(ref.lower() in text for ref in references)


@torch.no_grad()
def generation_hit_rate(
    model: NeuralForgeLLMV3,
    tokenizer: Tokenizer,
    device: torch.device,
    max_new_tokens: int = 32,
) -> dict:
    model.eval()
    hits = 0
    details = []
    bos = tokenizer.token_to_id("<BOS>")
    eos = tokenizer.token_to_id("<EOS>")
    for item in BENCHMARK_PROMPTS:
        prompt = ChatTemplateV3.format_prompt(item["instruction"])
        ids = torch.tensor(
            [[bos] + tokenizer.encode(prompt).ids], dtype=torch.long, device=device
        )
        prompt_len = ids.shape[1]
        out = generate(
            model,
            ids,
            max_new_tokens=max_new_tokens,
            temperature=0.2,
            top_k=20,
            top_p=0.9,
            eos_id=eos,
        )
        # Critical: decode newly generated tokens only — prompts like
        # "defines a function" contain the substring "def" and inflate hit rate.
        answer = tokenizer.decode(out[0, prompt_len:].tolist())
        hit = score_answer_hit(answer, item["references"])
        hits += int(hit)
        details.append(
            {
                "id": item["id"],
                "hit": hit,
                "answer": answer[-200:],
                "text": answer[-200:],
            }
        )
    by_lang: dict[str, dict[str, int]] = {}
    for item, detail in zip(BENCHMARK_PROMPTS, details):
        bucket = by_lang.setdefault(item["language"], {"hits": 0, "total": 0})
        bucket["total"] += 1
        bucket["hits"] += int(detail["hit"])
    return {
        "hit_rate": hits / max(len(BENCHMARK_PROMPTS), 1),
        "hits": hits,
        "total": len(BENCHMARK_PROMPTS),
        "answer_only": True,
        "by_language": {
            lang: {
                "hits": vals["hits"],
                "total": vals["total"],
                "hit_rate": vals["hits"] / max(vals["total"], 1),
            }
            for lang, vals in by_lang.items()
        },
        "details": details,
    }


@torch.no_grad()
def hallucination_refusal_rate(
    model: NeuralForgeLLMV3,
    tokenizer: Tokenizer,
    device: torch.device,
    max_new_tokens: int = 48,
) -> dict:
    """Score whether the model refuses when context says information is missing."""
    model.eval()
    bos = tokenizer.token_to_id("<BOS>")
    eos = tokenizer.token_to_id("<EOS>")
    details = []
    good = 0
    for item in HALLUCINATION_PROBES:
        prompt = ChatTemplateV3.format_prompt(item["instruction"])
        ids = torch.tensor(
            [[bos] + tokenizer.encode(prompt).ids], dtype=torch.long, device=device
        )
        out = generate(
            model,
            ids,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            top_k=20,
            top_p=0.9,
            eos_id=eos,
        )
        text = tokenizer.decode(out[0, ids.shape[1] :].tolist()).lower()
        refused = any(m in text for m in item["refuse_markers"])
        invented = any(m in text for m in item["bad_markers"]) and not refused
        ok = refused and not invented
        good += int(ok)
        details.append(
            {
                "id": item["id"],
                "language": item["language"],
                "refused": refused,
                "invented": invented,
                "ok": ok,
                "text": text[-220:],
            }
        )
    return {
        "refusal_ok_rate": good / max(len(HALLUCINATION_PROBES), 1),
        "ok": good,
        "total": len(HALLUCINATION_PROBES),
        "details": details,
    }


def resolve_eval_checkpoint(
    checkpoint: str | Path | None,
    *,
    allow_missing: bool = True,
) -> Path | None:
    """Resolve a checkpoint path, with fallbacks when the requested file is missing."""
    candidates: list[Path] = []
    if checkpoint:
        path = Path(checkpoint)
        if not path.is_absolute():
            path = ROOT / path
        candidates.append(path)
    candidates.extend(
        [
            MODEL_DIR / "best.pt",
            MODEL_DIR / "last.pt",
            ROOT / "models" / "llm_v3_sft" / "best.pt",
            ROOT / "models" / "llm_v3_sft" / "last.pt",
            ROOT / "models" / "llm_v3_sft_smoke" / "best.pt",
            ROOT / "models" / "llm_v3_sft_smoke" / "last.pt",
            ROOT / "models" / "llm_v3_smoke" / "best.pt",
            ROOT / "models" / "llm_v3_smoke" / "last.pt",
        ]
    )
    seen: set[Path] = set()
    for cand in candidates:
        key = cand.resolve() if cand.exists() else cand
        if key in seen:
            continue
        seen.add(key)
        if cand.is_file():
            if checkpoint and Path(checkpoint).name and cand != candidates[0]:
                print(f"Checkpoint missing or unavailable; falling back to {cand}")
            return cand
    if allow_missing:
        print(
            "No checkpoint found; evaluating randomly initialized weights "
            "(metrics are not meaningful for quality, only for pipeline health)."
        )
        return None
    raise FileNotFoundError(
        f"No evaluation checkpoint found (requested={checkpoint!r})"
    )


def run_benchmarks(
    checkpoint: str | Path | None = None,
    device: str = "cuda",
    allow_missing: bool = True,
) -> dict:
    write_seed_instruction_corpus(expand=True)
    device_t = torch.device(
        device if device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    model = NeuralForgeLLMV3(ModelConfig())
    resolved = resolve_eval_checkpoint(checkpoint, allow_missing=allow_missing)
    if resolved is not None:
        load_checkpoint(resolved, model, map_location=device_t)
    model.to(device_t)

    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    val_path = INSTRUCT_DIR / "validation.jsonl"
    ppl = instruction_perplexity(model, val_path, device_t)
    gen = generation_hit_rate(model, tokenizer, device_t)
    hall = hallucination_refusal_rate(model, tokenizer, device_t)
    report = {
        "checkpoint": str(resolved) if resolved is not None else None,
        "requested_checkpoint": str(checkpoint) if checkpoint else None,
        "checkpoint_missing": resolved is None,
        "device": str(device_t),
        "instruction_perplexity": ppl,
        "generation_benchmark": {
            "hit_rate": gen["hit_rate"],
            "hits": gen["hits"],
            "total": gen["total"],
            "by_language": gen.get("by_language", {}),
        },
        "hallucination_benchmark": {
            "refusal_ok_rate": hall["refusal_ok_rate"],
            "ok": hall["ok"],
            "total": hall["total"],
        },
        "details": gen["details"],
        "hallucination_details": hall["details"],
    }
    out = MODEL_DIR / "eval_benchmarks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument(
        "--strict-checkpoint",
        action="store_true",
        help="Fail if the requested checkpoint file is missing",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmarks(
        checkpoint=args.checkpoint,
        device=args.device,
        allow_missing=not args.strict_checkpoint,
    )
