"""Unified NeuralForge LLM v3 training pipeline (local / free data only).

Stages:
  prepare  — clean, dedupe, tokenize multilingual licensed corpus
  instruct — expand multilingual instruction JSONL for SFT
  pretrain — continued pretraining with checkpoint resume + auto eval
  sft      — supervised fine-tuning with resume + auto eval
  eval     — multilingual instruction perplexity + generation benchmarks
  verify   — tokenizer / checkpoint compatibility checks

Does not start GPU jobs automatically; invoke stages explicitly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai_engine.llm_v3.corpus_pipeline import HQ_DIR, CorpusPipeline
from ai_engine.llm_v3.dataset import MODEL_DIR, ROOT
from ai_engine.llm_v3.eval_benchmarks import run_benchmarks
from ai_engine.llm_v3.instruction_dataset import (
    INSTRUCT_DIR,
    write_seed_instruction_corpus,
)


def cmd_prepare(args: argparse.Namespace) -> dict:
    out = Path(args.output_dir) if args.output_dir else HQ_DIR
    summary = CorpusPipeline(
        output_dir=out,
        limit_per_source=args.limit_per_source,
        val_ratio=args.val_ratio,
    ).run(
        include_wikipedia=not args.no_wikipedia,
        include_fineweb=not args.no_fineweb,
        include_code=not args.no_code,
        include_math=not args.no_math,
        build_memmap=not args.no_memmap,
        append=args.append,
        offline_seeds_only=args.offline_seeds_only,
    )
    instruct = write_seed_instruction_corpus(INSTRUCT_DIR, expand=True)
    summary["instructions"] = instruct
    return summary


def cmd_instruct(args: argparse.Namespace) -> dict:
    return write_seed_instruction_corpus(
        Path(args.output_dir) if args.output_dir else INSTRUCT_DIR,
        expand=args.expand,
    )


def cmd_pretrain(args: argparse.Namespace) -> dict:
    from ai_engine.llm_v3.config import TrainingConfig
    from ai_engine.llm_v3.training import train

    cfg = TrainingConfig()
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.device is not None:
        cfg.device = args.device

    resume = args.resume
    if args.resume_last:
        resume = str(MODEL_DIR / "last.pt")
    if args.no_resume:
        resume = None

    return train(
        train_cfg=cfg,
        resume=resume,
        smoke=args.smoke,
        extend_max_steps=args.extend_steps,
        prefer_memmap=not args.no_memmap,
        hq=args.hq,
        strict_fingerprint=not args.allow_fingerprint_mismatch,
        accept_new_corpus=args.accept_new_corpus,
        eval_before=args.eval_before,
        eval_after=not args.no_eval_after,
    )


def cmd_sft(args: argparse.Namespace) -> dict:
    from ai_engine.llm_v3.sft_training import train_sft

    write_seed_instruction_corpus(INSTRUCT_DIR, expand=True)
    return train_sft(
        base_checkpoint=args.base,
        dataset_dir=INSTRUCT_DIR,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
        lr=args.lr,
        device=args.device,
        smoke=args.smoke,
        resume=args.resume,
        eval_before=args.eval_before,
        eval_after=not args.no_eval_after,
    )


def cmd_eval(args: argparse.Namespace) -> dict:
    return run_benchmarks(
        checkpoint=args.checkpoint,
        device=args.device,
        allow_missing=True,
    )


def cmd_verify(args: argparse.Namespace) -> dict:
    from ai_engine.llm_v3.integrity import (
        verify_checkpoint_compatibility,
        verify_tokenizer_specials,
    )

    report = {"tokenizer": verify_tokenizer_specials(MODEL_DIR / "tokenizer.json")}
    if args.checkpoint:
        path = Path(args.checkpoint)
        if not path.is_absolute():
            path = ROOT / path
        report["checkpoint"] = verify_checkpoint_compatibility(
            path,
            strict=not args.allow_mismatch,
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="Build/expand cleaned multilingual corpus")
    prep.add_argument("--limit-per-source", type=int, default=500)
    prep.add_argument("--output-dir", type=str, default=None)
    prep.add_argument("--append", action="store_true")
    prep.add_argument("--no-memmap", action="store_true")
    prep.add_argument("--no-wikipedia", action="store_true")
    prep.add_argument("--no-fineweb", action="store_true")
    prep.add_argument("--no-code", action="store_true")
    prep.add_argument("--no-math", action="store_true")
    prep.add_argument("--offline-seeds-only", action="store_true")
    prep.add_argument("--val-ratio", type=float, default=0.1)
    prep.set_defaults(func=cmd_prepare)

    inst = sub.add_parser("instruct", help="Write/expand instruction JSONL")
    inst.add_argument("--output-dir", type=str, default=None)
    inst.add_argument("--expand", action="store_true", default=True)
    inst.set_defaults(func=cmd_instruct)

    pre = sub.add_parser("pretrain", help="Continued pretraining (resume-aware)")
    pre.add_argument("--resume", type=str, default=None)
    pre.add_argument("--resume-last", action="store_true")
    pre.add_argument("--no-resume", action="store_true")
    pre.add_argument("--extend-steps", type=int, default=None)
    pre.add_argument("--max-steps", type=int, default=None)
    pre.add_argument("--batch-size", type=int, default=None)
    pre.add_argument("--device", type=str, default=None)
    pre.add_argument("--hq", action="store_true")
    pre.add_argument("--no-memmap", action="store_true")
    pre.add_argument("--allow-fingerprint-mismatch", action="store_true")
    pre.add_argument(
        "--accept-new-corpus",
        action="store_true",
        help="Intentional continued pretraining on expanded corpus (new fingerprint)",
    )
    pre.add_argument("--eval-before", action="store_true")
    pre.add_argument("--no-eval-after", action="store_true")
    pre.add_argument("--smoke", action="store_true")
    pre.set_defaults(func=cmd_pretrain)

    sft = sub.add_parser("sft", help="Supervised fine-tuning")
    sft.add_argument("--base", type=str, default=str(MODEL_DIR / "best.pt"))
    sft.add_argument("--resume", type=str, default=None)
    sft.add_argument("--max-steps", type=int, default=200)
    sft.add_argument("--batch-size", type=int, default=2)
    sft.add_argument("--grad-accum", type=int, default=4)
    sft.add_argument("--seq-len", type=int, default=512)
    sft.add_argument("--lr", type=float, default=5e-5)
    sft.add_argument("--device", type=str, default="cuda")
    sft.add_argument("--eval-before", action="store_true")
    sft.add_argument("--no-eval-after", action="store_true")
    sft.add_argument("--smoke", action="store_true")
    sft.set_defaults(func=cmd_sft)

    ev = sub.add_parser("eval", help="Multilingual evaluation benchmarks")
    ev.add_argument("--checkpoint", type=str, default=str(MODEL_DIR / "best.pt"))
    ev.add_argument("--device", type=str, default="cuda")
    ev.set_defaults(func=cmd_eval)

    ver = sub.add_parser("verify", help="Tokenizer/checkpoint compatibility")
    ver.add_argument("--checkpoint", type=str, default=str(MODEL_DIR / "best.pt"))
    ver.add_argument("--allow-mismatch", action="store_true")
    ver.set_defaults(func=cmd_verify)

    return p


def main(argv: list[str] | None = None) -> dict:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = args.func(args)
    print(json.dumps({"command": args.command, "result_keys": list(result)}, indent=2))
    return result


if __name__ == "__main__":
    main()
