"""Supervised fine-tuning for NeuralForge LLM v3."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from ai_engine.llm_v3.config import ModelConfig, TrainingConfig
from ai_engine.llm_v3.dataset import MODEL_DIR, ROOT
from ai_engine.llm_v3.instruction_dataset import (
    IGNORE_INDEX,
    INSTRUCT_DIR,
    InstructionDatasetV3,
    write_seed_instruction_corpus,
)
from ai_engine.llm_v3.model import NeuralForgeLLMV3
from ai_engine.llm_v3.training import (
    cosine_with_warmup,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)


def evaluate_sft(
    model: NeuralForgeLLMV3,
    loader: DataLoader,
    device: torch.device,
    precision: str = "bf16",
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    use_autocast = device.type == "cuda" and precision in {"bf16", "fp16"}
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.no_grad():
        for batch in loader:
            x = batch["input_ids"].to(device)
            y = batch["labels"].to(device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
                loss = model(x, labels=y)["loss"]
            n = int((y != IGNORE_INDEX).sum().item())
            total_loss += float(loss.item()) * max(n, 1)
            total_tokens += max(n, 1)
    mean = total_loss / max(total_tokens, 1)
    model.train()
    return {
        "val_loss": mean,
        "perplexity": math.exp(min(mean, 20.0)),
        "response_tokens": float(total_tokens),
    }


def train_sft(
    base_checkpoint: str | Path | None = None,
    dataset_dir: Path = INSTRUCT_DIR,
    max_steps: int = 200,
    batch_size: int = 2,
    grad_accum: int = 4,
    seq_len: int = 512,
    lr: float = 5e-5,
    device: str = "cuda",
    smoke: bool = False,
    resume: str | None = None,
    eval_before: bool = False,
    eval_after: bool = True,
) -> dict:
    from ai_engine.llm_v3.dataset import file_fingerprint
    from ai_engine.llm_v3.integrity import (
        combine_fingerprints,
        tokenizer_fingerprint,
        write_json,
    )

    # Only create the seed corpus when it is missing; never append to (and
    # thereby silently change the fingerprint of) an existing dataset.
    write_seed_instruction_corpus(dataset_dir, expand=False)
    if smoke:
        max_steps = min(max_steps, 5)
        grad_accum = min(grad_accum, 2)

    set_seed(42)
    device_t = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    model_cfg = ModelConfig()
    train_cfg = TrainingConfig(
        device=str(device_t),
        batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        min_learning_rate=lr * 0.1,
        max_steps=max_steps,
        warmup_steps=max(1, max_steps // 10),
        eval_interval=max(1, max_steps // 2),
        save_interval=max(1, max_steps // 2),
        checkpoint_dir="models/llm_v3_sft" + ("_smoke" if smoke else ""),
        log_dir="runs/llm_v3_sft" + ("_smoke" if smoke else ""),
        early_stopping_patience=5,
    )

    model = NeuralForgeLLMV3(model_cfg).to(device_t)
    if train_cfg.gradient_checkpointing:
        model.enable_gradient_checkpointing(True)

    if base_checkpoint and not resume:
        path = Path(base_checkpoint)
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            raise FileNotFoundError(f"Base checkpoint not found: {path}")
        load_checkpoint(path, model, map_location=device_t)
        print(f"Loaded base checkpoint {path}")

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    start_step = 0
    best_val = float("inf")
    patience = train_cfg.early_stopping_patience
    micro_batches_seen = 0
    if resume:
        rpath = Path(resume)
        if not rpath.is_absolute():
            rpath = ROOT / rpath
        if not rpath.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {rpath}")
        ckpt = load_checkpoint(rpath, model, optimizer, map_location=device_t)
        start_step = int(ckpt.get("step", 0))
        best_val = float(ckpt.get("best_val_loss", best_val))
        if ckpt.get("patience_left") is not None:
            patience = int(ckpt["patience_left"])
        micro_batches_seen = int(ckpt.get("micro_batches_seen") or 0)
        if ckpt.get("training_config", {}).get("max_steps", 0) > train_cfg.max_steps:
            train_cfg.max_steps = int(ckpt["training_config"]["max_steps"])
        print(f"Resumed SFT from {rpath} at step {start_step}")

    train_ds = InstructionDatasetV3(dataset_dir / "train.jsonl", max_length=seq_len)
    val_ds = InstructionDatasetV3(dataset_dir / "validation.jsonl", max_length=seq_len)
    if smoke:
        train_ds.samples = train_ds.samples[: min(4, len(train_ds.samples))]
        val_ds.samples = val_ds.samples[: min(2, len(val_ds.samples))]

    tok_fp = tokenizer_fingerprint(MODEL_DIR / "tokenizer.json")
    dataset_fp = combine_fingerprints(
        file_fingerprint(dataset_dir / "train.jsonl"),
        file_fingerprint(dataset_dir / "validation.jsonl"),
        tok_fp,
    )

    if resume:
        # Same guarantee as pretraining: never resume on a different corpus/tokenizer.
        ckpt_fp = ckpt.get("dataset_fingerprint")
        if ckpt_fp and ckpt_fp != dataset_fp:
            raise ValueError(
                "SFT dataset fingerprint mismatch while resuming: "
                f"checkpoint={ckpt_fp[:16]}... current={dataset_fp[:16]}..."
            )
        ckpt_tok = ckpt.get("tokenizer_fingerprint")
        if ckpt_tok and ckpt_tok != tok_fp:
            raise ValueError(
                "SFT tokenizer fingerprint mismatch while resuming: "
                f"checkpoint={ckpt_tok[:16]}... current={tok_fp[:16]}..."
            )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    ckpt_dir = ROOT / train_cfg.checkpoint_dir
    log_dir = ROOT / train_cfg.log_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(log_dir))
    eval_reports: dict = {}

    if eval_before and not smoke:
        from ai_engine.llm_v3.eval_benchmarks import run_benchmarks

        snap = ckpt_dir / "_eval_snapshot.pt"
        save_checkpoint(
            snap,
            model,
            optimizer,
            start_step,
            best_val,
            train_cfg,
            model_cfg,
            dataset_fingerprint=dataset_fp,
            tokenizer_fingerprint=tok_fp,
            patience_left=patience,
            micro_batches_seen=micro_batches_seen,
        )
        eval_reports["before"] = run_benchmarks(checkpoint=snap, device=str(device_t))
        write_json(ckpt_dir / "eval_before.json", eval_reports["before"])
        snap.unlink(missing_ok=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = start_step
    micro = 0
    running = 0.0
    data_iter = iter(train_loader)
    use_autocast = device_t.type == "cuda"
    t0 = time.perf_counter()
    interrupted = False

    if micro_batches_seen > 0 and len(train_loader) > 0:
        skip = micro_batches_seen % max(len(train_loader), 1)
        for _ in range(skip):
            try:
                next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                next(data_iter)

    try:
        while step < train_cfg.max_steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)
            micro_batches_seen += 1

            x = batch["input_ids"].to(device_t)
            y = batch["labels"].to(device_t)
            # Guard: response-only labels must include some supervised tokens.
            if int((y != IGNORE_INDEX).sum().item()) == 0:
                continue
            lr_now = cosine_with_warmup(
                step,
                train_cfg.warmup_steps,
                train_cfg.max_steps,
                train_cfg.learning_rate,
                train_cfg.min_learning_rate,
            )
            for g in optimizer.param_groups:
                g["lr"] = lr_now

            with torch.autocast(
                device_type=device_t.type, dtype=torch.bfloat16, enabled=use_autocast
            ):
                loss = model(x, labels=y)["loss"] / train_cfg.gradient_accumulation_steps
            loss.backward()
            running += float(loss.item()) * train_cfg.gradient_accumulation_steps
            micro += 1
            if micro < train_cfg.gradient_accumulation_steps:
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            micro = 0

            writer.add_scalar("sft/train_loss", running, step)
            writer.add_scalar("sft/lr", lr_now, step)
            if device_t.type == "cuda":
                writer.add_scalar(
                    "sft/vram_allocated_gb",
                    torch.cuda.memory_allocated(device_t) / (1024**3),
                    step,
                )
            print(
                f"sft step {step}/{train_cfg.max_steps} loss={running:.4f} lr={lr_now:.2e}"
            )
            running = 0.0

            if step % train_cfg.eval_interval == 0 or step == train_cfg.max_steps:
                metrics = evaluate_sft(model, val_loader, device_t)
                for k, v in metrics.items():
                    writer.add_scalar(f"sft_val/{k}", v, step)
                print(
                    f"sft eval step={step} val_loss={metrics['val_loss']:.4f} "
                    f"ppl={metrics['perplexity']:.2f}"
                )
                if metrics["val_loss"] < best_val - 1e-4:
                    best_val = metrics["val_loss"]
                    patience = train_cfg.early_stopping_patience
                    save_checkpoint(
                        ckpt_dir / "best.pt",
                        model,
                        optimizer,
                        step,
                        best_val,
                        train_cfg,
                        model_cfg,
                        dataset_fingerprint=dataset_fp,
                        tokenizer_fingerprint=tok_fp,
                        patience_left=patience,
                        micro_batches_seen=micro_batches_seen,
                    )
                else:
                    patience -= 1
                    if patience <= 0:
                        print("SFT early stopping")
                        break

            if step % train_cfg.save_interval == 0 or step == train_cfg.max_steps:
                save_checkpoint(
                    ckpt_dir / "last.pt",
                    model,
                    optimizer,
                    step,
                    best_val,
                    train_cfg,
                    model_cfg,
                    dataset_fingerprint=dataset_fp,
                    tokenizer_fingerprint=tok_fp,
                    patience_left=patience,
                    micro_batches_seen=micro_batches_seen,
                )
    except KeyboardInterrupt:
        interrupted = True
        print(f"KeyboardInterrupt at SFT step {step}; saving interrupt checkpoint...")
        save_checkpoint(
            ckpt_dir / "interrupt.pt",
            model,
            optimizer,
            step,
            best_val,
            train_cfg,
            model_cfg,
            dataset_fingerprint=dataset_fp,
            tokenizer_fingerprint=tok_fp,
            patience_left=patience,
            micro_batches_seen=micro_batches_seen,
            extra={"interrupted": True},
        )
        save_checkpoint(
            ckpt_dir / "last.pt",
            model,
            optimizer,
            step,
            best_val,
            train_cfg,
            model_cfg,
            dataset_fingerprint=dataset_fp,
            tokenizer_fingerprint=tok_fp,
            patience_left=patience,
            micro_batches_seen=micro_batches_seen,
            extra={"interrupted": True},
        )
        print(f"Saved {ckpt_dir / 'interrupt.pt'} and last.pt")

    writer.close()
    summary = {
        "steps": step,
        "best_val_loss": best_val,
        "elapsed_sec": time.perf_counter() - t0,
        "checkpoint_dir": str(ckpt_dir),
        "dataset_fingerprint": dataset_fp,
        "tokenizer_fingerprint": tok_fp,
        "interrupted": interrupted,
    }
    if eval_after and not smoke:
        from ai_engine.llm_v3.eval_benchmarks import run_benchmarks

        best_path = ckpt_dir / "best.pt"
        eval_ckpt = best_path if best_path.is_file() else ckpt_dir / "last.pt"
        if eval_ckpt.is_file():
            eval_reports["after"] = run_benchmarks(
                checkpoint=eval_ckpt, device=str(device_t)
            )
            write_json(ckpt_dir / "eval_after.json", eval_reports["after"])
            summary["eval_after"] = {
                "hit_rate": eval_reports["after"]
                .get("generation_benchmark", {})
                .get("hit_rate"),
                "perplexity": eval_reports["after"]
                .get("instruction_perplexity", {})
                .get("perplexity"),
            }
    if eval_reports:
        summary["eval_reports"] = {k: True for k in eval_reports}
    (ckpt_dir / "sft_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("SFT summary:", summary)
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-checkpoint", type=str, default=None)
    p.add_argument("--dataset-dir", type=Path, default=INSTRUCT_DIR)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--eval-before", action="store_true")
    p.add_argument("--no-eval-after", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_sft(
        base_checkpoint=args.base_checkpoint,
        dataset_dir=args.dataset_dir,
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
