"""Train Qwen2.5-1.5B-Instruct with PEFT LoRA (optional bitsandbytes QLoRA).

Optimized for RTX 4060 Ti 8GB:
  - bf16 LoRA + gradient checkpointing by default
  - batch_size=1, grad_accum=8, max_seq_len auto-throttled when VRAM is tight
  - QLoRA (4-bit) only when bitsandbytes is installed and --qlora is set
  - Checkpoint resume via Hugging Face Trainer
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai_engine.qwen_lora.config import QwenLoraConfig
from ai_engine.qwen_lora.dataset import load_train_eval_datasets, write_qwen_instruction_corpus
from ai_engine.qwen_lora.verify_compat import bitsandbytes_available, estimate_vram_gb


def build_peft_config(cfg: QwenLoraConfig):
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=list(cfg.target_modules),
    )


def auto_tune_for_vram(cfg: QwenLoraConfig, device: str) -> QwenLoraConfig:
    """Shrink sequence length / enable conservative settings for RTX 4060 Ti 8GB."""
    if device != "cuda":
        return cfg
    try:
        import torch

        if not torch.cuda.is_available():
            return cfg
        free_gb = torch.cuda.mem_get_info()[0] / (1024**3)
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    except Exception:
        return cfg

    est = estimate_vram_gb(cfg)["estimated_train_vram_gb"]
    if free_gb < 3.5:
        raise RuntimeError(
            f"Only {free_gb:.1f} GB free VRAM; refuse to start Qwen LoRA. "
            "Wait for the current GPU job to finish."
        )
    # 8GB card: keep batch=1, longer accum, capped context.
    cfg.per_device_train_batch_size = 1
    if total_gb <= 8.5:
        cfg.max_seq_len = min(cfg.max_seq_len, 768)
        cfg.gradient_accumulation_steps = max(cfg.gradient_accumulation_steps, 16)
        cfg.lora_r = min(cfg.lora_r, 16)
    if free_gb < 5.5 or est > free_gb * 0.85:
        cfg.max_seq_len = min(cfg.max_seq_len, 512)
        cfg.gradient_accumulation_steps = max(cfg.gradient_accumulation_steps, 16)
        print(
            f"VRAM tune: free={free_gb:.1f}/{total_gb:.1f}GB est={est:.1f}GB -> "
            f"max_seq_len={cfg.max_seq_len}, accum={cfg.gradient_accumulation_steps}"
        )
    else:
        print(
            f"VRAM OK: free={free_gb:.1f}/{total_gb:.1f}GB "
            f"max_seq_len={cfg.max_seq_len}, accum={cfg.gradient_accumulation_steps}"
        )
    return cfg


def load_model_and_tokenizer(cfg: QwenLoraConfig, device: str = "cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if cfg.bf16 and device == "cuda" else torch.float32
    model_kwargs: dict = {
        "trust_remote_code": True,
        "dtype": dtype,
        # Hub kernels (liger/triton) are unreliable on Windows; keep vanilla PyTorch.
        "use_kernels": False,
    }

    if cfg.use_qlora:
        if not bitsandbytes_available():
            raise RuntimeError(
                "QLoRA requested but bitsandbytes is not installed. "
                "Use bf16 LoRA instead, or pip install bitsandbytes."
            )
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model_kwargs["device_map"] = "auto"
    elif device == "cuda":
        model_kwargs["device_map"] = {"": 0}
    else:
        model_kwargs["device_map"] = {"": "cpu"}
        model_kwargs["dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **model_kwargs)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.config.use_cache = False
    return model, tokenizer


def find_latest_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.is_dir():
        return None
    checkpoints = sorted(
        (p for p in output_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    return str(checkpoints[-1]) if checkpoints else None


def build_sft_config(
    cfg: QwenLoraConfig,
    *,
    output_dir: Path,
    device: str,
    smoke: bool,
):
    """Build SFTConfig compatible with TRL 1.20 + Transformers 5.x.

    Transformers 5.27 dropped ``warmup_ratio``; only ``warmup_steps`` is valid.
    Unsupported kwargs are filtered so upgrades do not crash training.
    """
    import dataclasses

    from trl import SFTConfig

    do_eval = not smoke
    eval_steps = max(10, cfg.save_steps)
    # Prefer warmup_steps only — never pass warmup_ratio on this stack.
    requested = {
        "output_dir": str(output_dir),
        "num_train_epochs": cfg.num_train_epochs,
        "max_steps": cfg.max_steps,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "learning_rate": cfg.learning_rate,
        "warmup_steps": max(0, int(cfg.warmup_steps)),
        "weight_decay": cfg.weight_decay,
        "logging_steps": cfg.logging_steps,
        "save_steps": cfg.save_steps if not smoke else max(1, cfg.max_steps),
        "eval_strategy": "steps" if do_eval else "no",
        "eval_steps": eval_steps if do_eval else None,
        "bf16": cfg.bf16 and device == "cuda" and not smoke,
        "fp16": False,
        "report_to": [],
        "seed": cfg.seed,
        "max_length": cfg.max_seq_len,
        "packing": False,
        "dataset_kwargs": {"skip_prepare_dataset": False},
        "save_total_limit": 3,
        "load_best_model_at_end": do_eval,
        "metric_for_best_model": "eval_loss" if do_eval else None,
        "greater_is_better": False if do_eval else None,
    }
    valid = {f.name for f in dataclasses.fields(SFTConfig)}
    # Transformers 5.27+: prefer activation_checkpointing; fall back to gradient_*.
    if "activation_checkpointing" in valid:
        requested["activation_checkpointing"] = cfg.gradient_checkpointing
        requested["activation_checkpointing_kwargs"] = {"use_reentrant": False}
    else:
        requested["gradient_checkpointing"] = cfg.gradient_checkpointing
        requested["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    # Drop Nones so TRL/Transformers defaults apply cleanly.
    requested = {k: v for k, v in requested.items() if v is not None}
    # Explicitly reject removed Transformers 5 args if present upstream.
    blocked = {"warmup_ratio"}
    filtered = {
        k: v for k, v in requested.items() if k in valid and k not in blocked
    }
    dropped = sorted(set(requested) - set(filtered) - blocked)
    if dropped:
        print(f"SFTConfig: dropping unsupported args for this TRL/Transformers: {dropped}")
    return SFTConfig(**filtered)


def train_lora(
    cfg: QwenLoraConfig | None = None,
    smoke: bool = False,
    device: str = "cuda",
    resume: str | bool | None = None,
    eval_before: bool = False,
    eval_after: bool = True,
) -> dict:
    cfg = cfg or QwenLoraConfig()
    if smoke:
        cfg.max_steps = 2
        cfg.per_device_train_batch_size = 1
        cfg.gradient_accumulation_steps = 1
        cfg.logging_steps = 1
        cfg.save_steps = 2
        cfg.warmup_steps = min(cfg.warmup_steps, 1)
        cfg.max_seq_len = min(cfg.max_seq_len, 256)
        cfg.output_dir = str(
            Path(cfg.output_dir).with_name(Path(cfg.output_dir).name + "_smoke")
        )
    else:
        cfg = auto_tune_for_vram(cfg, device)

    # Build/load expanded corpus under cfg.dataset_path (default: *_expanded).
    write_qwen_instruction_corpus(cfg.dataset_path, expanded=True)
    train_ds, eval_ds = load_train_eval_datasets(cfg.dataset_path, ensure_expanded=True)
    if smoke:
        train_ds = train_ds.select(range(min(4, len(train_ds))))
        eval_ds = eval_ds.select(range(min(2, len(eval_ds))))

    model, tokenizer = load_model_and_tokenizer(cfg, device=device)
    peft_config = build_peft_config(cfg)

    from trl import SFTTrainer

    out_dir = cfg.output_path
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_args = build_sft_config(cfg, output_dir=out_dir, device=device, smoke=smoke)

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=None if smoke else eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    eval_reports: dict = {}
    if eval_before and not smoke:
        try:
            eval_reports["before"] = trainer.evaluate()
        except Exception as exc:
            eval_reports["before_error"] = str(exc)

    resume_from = None
    if resume is True or resume == "auto":
        resume_from = find_latest_checkpoint(out_dir)
    elif isinstance(resume, str) and resume:
        resume_from = resume

    interrupted = False
    train_result = None
    try:
        train_result = trainer.train(resume_from_checkpoint=resume_from)
    except KeyboardInterrupt:
        interrupted = True
        print("KeyboardInterrupt during Qwen LoRA; saving adapter checkpoint...")
        trainer.save_model(str(out_dir / "interrupt"))
        tokenizer.save_pretrained(str(out_dir / "interrupt"))

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    if eval_after and not smoke and not interrupted:
        try:
            eval_reports["after"] = trainer.evaluate()
        except Exception as exc:
            eval_reports["after_error"] = str(exc)

    metrics = dict(train_result.metrics) if train_result is not None else {}
    summary = {
        "output_dir": str(out_dir),
        "model_id": cfg.model_id,
        "use_qlora": cfg.use_qlora,
        "smoke": smoke,
        "device": device,
        "max_seq_len": cfg.max_seq_len,
        "resume_from": resume_from,
        "interrupted": interrupted,
        "metrics": metrics,
        "eval_reports": eval_reports,
        "train_samples": len(train_ds),
        "eval_samples": len(eval_ds),
        "vram_estimate": estimate_vram_gb(cfg),
        "sft_warmup": "warmup_steps",
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", type=str, default=QwenLoraConfig.model_id)
    p.add_argument("--output-dir", type=str, default=QwenLoraConfig.output_dir)
    p.add_argument("--dataset-dir", type=str, default=QwenLoraConfig.dataset_dir)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--qlora", action="store_true")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint path or 'auto' to resume latest checkpoint-*",
    )
    p.add_argument("--eval-before", action="store_true")
    p.add_argument("--no-eval-after", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = QwenLoraConfig(
        model_id=args.model_id,
        output_dir=args.output_dir,
        dataset_dir=args.dataset_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lora_r=args.lora_r,
        max_seq_len=args.max_seq_len,
        use_qlora=args.qlora,
    )
    train_lora(
        cfg,
        smoke=args.smoke,
        device=args.device,
        resume=args.resume,
        eval_before=args.eval_before,
        eval_after=not args.no_eval_after,
    )
