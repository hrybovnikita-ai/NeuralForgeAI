from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from ai_engine.llm_v3.config import ModelConfig, TrainingConfig
from ai_engine.llm_v3.dataset import (
    DATA_DIR,
    MODEL_DIR,
    ROOT,
    MemmapTokenDataset,
    NeuralForgeDataset,
)
from ai_engine.llm_v3.evaluation import evaluate
from ai_engine.llm_v3.model import NeuralForgeLLMV3


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def format_eta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}h{m:02d}m"
    return f"{m:d}m{s:02d}s"


def cosine_with_warmup(
    step: int,
    warmup_steps: int,
    max_steps: int,
    lr: float,
    min_lr: float,
) -> float:
    if step < warmup_steps:
        return lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (lr - min_lr) * cosine


def atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_checkpoint(
    path: Path,
    model: NeuralForgeLLMV3,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val_loss: float,
    train_cfg: TrainingConfig,
    model_cfg: ModelConfig,
    scaler: torch.amp.GradScaler | None = None,
    dataset_fingerprint: str | None = None,
    val_fingerprint: str | None = None,
    tokenizer_fingerprint: str | None = None,
    patience_left: int | None = None,
    micro_batches_seen: int | None = None,
    extra: dict | None = None,
) -> None:
    from ai_engine.llm_v3.integrity import tokenizer_fingerprint as tok_fp

    payload = {
        "step": step,
        "best_val_loss": best_val_loss,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "model_config": model_cfg.to_dict(),
        "training_config": train_cfg.to_dict(),
        "dataset_fingerprint": dataset_fingerprint,
        "val_fingerprint": val_fingerprint,
        "tokenizer_fingerprint": tokenizer_fingerprint or tok_fp(MODEL_DIR / "tokenizer.json"),
        "patience_left": patience_left,
        "micro_batches_seen": micro_batches_seen,
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    if scaler is not None:
        payload["scaler_state"] = scaler.state_dict()
    if extra:
        payload.update(extra)
    atomic_torch_save(payload, path)


def load_checkpoint(
    path: Path,
    model: NeuralForgeLLMV3,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: str | torch.device = "cpu",
    expected_fingerprint: str | None = None,
    strict_fingerprint: bool = True,
) -> dict:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scaler is not None and "scaler_state" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state"])
    # Restore RNG only on full resume (optimizer present). Base-weight loads
    # often map tensors to CUDA and break ByteTensor RNG payloads.
    if optimizer is not None and ckpt.get("rng_state") is not None:
        try:
            rng = ckpt["rng_state"]
            if not isinstance(rng, torch.Tensor):
                rng = torch.tensor(rng, dtype=torch.uint8)
            elif rng.dtype != torch.uint8:
                rng = rng.to(dtype=torch.uint8)
            torch.set_rng_state(rng.cpu().contiguous())
        except Exception as exc:  # pragma: no cover
            print(f"Warning: could not restore CPU RNG state: {exc}")
    if (
        optimizer is not None
        and torch.cuda.is_available()
        and ckpt.get("cuda_rng_state") is not None
    ):
        try:
            # map_location may move the saved ByteTensors to CUDA, but the
            # setter only accepts CPU ByteTensors (otherwise TypeError).
            torch.cuda.set_rng_state_all(
                [
                    torch.as_tensor(state).detach().to("cpu", dtype=torch.uint8)
                    for state in ckpt["cuda_rng_state"]
                ]
            )
        except Exception as exc:  # pragma: no cover
            print(f"Warning: could not restore CUDA RNG state: {exc}")

    ckpt_fp = ckpt.get("dataset_fingerprint")
    if expected_fingerprint and ckpt_fp and ckpt_fp != expected_fingerprint:
        msg = (
            f"Dataset fingerprint mismatch: checkpoint={ckpt_fp[:16]}... "
            f"current={expected_fingerprint[:16]}..."
        )
        if strict_fingerprint:
            raise ValueError(msg)
        print("WARNING:", msg)
    return ckpt


def resolve_dataset(
    split: str,
    seq_len: int,
    prefer_memmap: bool = True,
    hq: bool = False,
):
    base = ROOT / "datasets" / ("llm_v3_hq" if hq else "llm_v3")
    memmap_dir = base / "memmap" / split
    jsonl = base / f"{split if split != 'validation' else 'validation'}.jsonl"
    if split == "train":
        jsonl = base / "train.jsonl"
    else:
        jsonl = base / "validation.jsonl"

    if prefer_memmap and (memmap_dir / "tokens.bin").exists():
        ds = MemmapTokenDataset(memmap_dir, seq_len=seq_len)
        return ds, ds.fingerprint, f"memmap:{memmap_dir}"

    # Fallback to legacy DATA_DIR if HQ missing
    if not jsonl.exists():
        jsonl = DATA_DIR / ("train.jsonl" if split == "train" else "validation.jsonl")
    ds = NeuralForgeDataset(jsonl, MODEL_DIR / "tokenizer.json", seq_len=seq_len)
    return ds, ds.fingerprint, f"jsonl:{jsonl}"


def build_loaders(
    seq_len: int,
    batch_size: int,
    smoke: bool = False,
    prefer_memmap: bool = True,
    hq: bool = False,
) -> tuple[DataLoader, DataLoader, str, str]:
    train_ds, train_fp, train_src = resolve_dataset(
        "train", seq_len, prefer_memmap=prefer_memmap, hq=hq
    )
    val_ds, val_fp, val_src = resolve_dataset(
        "validation", seq_len, prefer_memmap=prefer_memmap, hq=hq
    )
    from ai_engine.llm_v3.integrity import combine_fingerprints, tokenizer_fingerprint

    tok_fp = tokenizer_fingerprint(MODEL_DIR / "tokenizer.json")
    fingerprint = combine_fingerprints(train_fp, val_fp, tok_fp)
    print(f"Train source: {train_src}")
    print(f"Val source: {val_src}")
    print(f"Train fingerprint: {train_fp[:16]}...")
    print(f"Val fingerprint: {val_fp[:16]}...")
    print(f"Combined fingerprint: {fingerprint[:16]}...")
    if prefer_memmap:
        for label, src in (("train", train_src), ("validation", val_src)):
            if src.startswith("memmap:"):
                from ai_engine.llm_v3.dataset import MemmapTokenDataset

                MemmapTokenDataset.validate_fingerprint(Path(src.split(":", 1)[1]))

    if smoke:
        train_ds = Subset(train_ds, list(range(min(8, len(train_ds)))))
        val_ds = Subset(val_ds, list(range(min(4, len(val_ds)))))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return train_loader, val_loader, fingerprint, val_fp


def _empty_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train(
    model_cfg: ModelConfig | None = None,
    train_cfg: TrainingConfig | None = None,
    resume: str | None = None,
    smoke: bool = False,
    extend_max_steps: int | None = None,
    prefer_memmap: bool = True,
    hq: bool = False,
    strict_fingerprint: bool = True,
    accept_new_corpus: bool = False,
    eval_before: bool = False,
    eval_after: bool = True,
) -> dict:
    model_cfg = model_cfg or ModelConfig()
    train_cfg = train_cfg or TrainingConfig()

    if smoke:
        train_cfg.max_steps = min(train_cfg.max_steps, 5)
        train_cfg.eval_interval = 2
        train_cfg.save_interval = 5
        train_cfg.warmup_steps = 1
        train_cfg.gradient_accumulation_steps = min(
            train_cfg.gradient_accumulation_steps, 2
        )
        train_cfg.early_stopping_patience = 10
        train_cfg.log_dir = "runs/llm_v3_smoke"
        train_cfg.checkpoint_dir = "models/llm_v3_smoke"

    set_seed(train_cfg.seed)

    if train_cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    device = torch.device(train_cfg.device)
    ckpt_dir = ROOT / train_cfg.checkpoint_dir
    log_dir = ROOT / train_cfg.log_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, dataset_fp, val_fp = build_loaders(
        seq_len=model_cfg.max_seq_len,
        batch_size=train_cfg.batch_size,
        smoke=smoke,
        prefer_memmap=prefer_memmap,
        hq=hq,
    )

    from ai_engine.llm_v3.integrity import tokenizer_fingerprint, write_json

    tok_fp = tokenizer_fingerprint(MODEL_DIR / "tokenizer.json")
    # Legacy checkpoints stored train-only fingerprints before combined hashing.
    _, legacy_train_fp, _ = resolve_dataset(
        "train",
        model_cfg.max_seq_len,
        prefer_memmap=prefer_memmap,
        hq=hq,
    )

    model = NeuralForgeLLMV3(model_cfg).to(device)
    if train_cfg.gradient_checkpointing:
        model.enable_gradient_checkpointing(True)

    optimizer = AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
        betas=(0.9, 0.95),
    )

    use_fp16_scaler = device.type == "cuda" and train_cfg.precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
    use_autocast = device.type == "cuda" and train_cfg.precision in {"bf16", "fp16"}
    amp_dtype = torch.bfloat16 if train_cfg.precision == "bf16" else torch.float16

    start_step = 0
    best_val_loss = float("inf")
    patience_left = train_cfg.early_stopping_patience
    micro_batches_seen = 0
    eval_reports: dict = {}

    if resume:
        resume_path = Path(resume)
        if not resume_path.is_absolute():
            resume_path = ROOT / resume_path
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        # Accept either combined or legacy train-only fingerprints.
        ckpt_probe = torch.load(resume_path, map_location="cpu", weights_only=False)
        ckpt_fp = ckpt_probe.get("dataset_fingerprint")
        expected_fp = dataset_fp
        if ckpt_fp and ckpt_fp == legacy_train_fp:
            expected_fp = legacy_train_fp
        fingerprint_mismatch = bool(
            ckpt_fp and expected_fp and ckpt_fp != expected_fp and ckpt_fp != dataset_fp
        )
        if fingerprint_mismatch and not accept_new_corpus and strict_fingerprint:
            raise ValueError(
                "Dataset fingerprint mismatch while resuming. For intentional "
                "continued pretraining on an expanded corpus, pass "
                "--accept-new-corpus (records the new fingerprint in future "
                "checkpoints). To only warn, pass --allow-fingerprint-mismatch."
            )
        if fingerprint_mismatch and accept_new_corpus:
            print(
                "ACCEPT NEW CORPUS: checkpoint fingerprint "
                f"{ckpt_fp[:16]}... -> current {dataset_fp[:16]}... "
                "Future checkpoints will store the new combined fingerprint."
            )
            expected_fp = None  # do not fail load; new fp written on save
        ckpt = load_checkpoint(
            resume_path,
            model,
            optimizer,
            scaler if use_fp16_scaler else None,
            map_location=device,
            expected_fingerprint=expected_fp,
            strict_fingerprint=strict_fingerprint and not accept_new_corpus,
        )
        ckpt_tok = ckpt.get("tokenizer_fingerprint")
        if ckpt_tok and ckpt_tok != tok_fp:
            msg = (
                f"Tokenizer fingerprint mismatch: checkpoint={ckpt_tok[:16]}... "
                f"current={tok_fp[:16]}..."
            )
            if strict_fingerprint:
                raise ValueError(msg)
            print("WARNING:", msg)
        start_step = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", best_val_loss))
        if ckpt.get("patience_left") is not None:
            patience_left = int(ckpt["patience_left"])
        micro_batches_seen = int(ckpt.get("micro_batches_seen") or 0)
        # Allow extending beyond original schedule.
        # --extend-steps N means train N *additional* optimizer steps from start_step
        # (checkpoint 1000 + extend 1000 => max_steps 2000), not max(default, ...).
        prev_max = int(ckpt.get("training_config", {}).get("max_steps", train_cfg.max_steps))
        if extend_max_steps is not None:
            if extend_max_steps < 1:
                raise ValueError("--extend-steps must be >= 1")
            train_cfg.max_steps = start_step + extend_max_steps
        else:
            train_cfg.max_steps = max(train_cfg.max_steps, prev_max, start_step)
        print(
            f"Resumed from {resume_path} at step {start_step}; "
            f"max_steps={train_cfg.max_steps} "
            f"(additional={train_cfg.max_steps - start_step}); "
            f"patience_left={patience_left}"
        )

    if eval_before and not smoke:
        from ai_engine.llm_v3.eval_benchmarks import run_benchmarks

        pre_path = ckpt_dir / "eval_before.json"
        # Persist current weights temporarily for consistent eval API
        tmp_eval = ckpt_dir / "_eval_snapshot.pt"
        save_checkpoint(
            tmp_eval,
            model,
            optimizer,
            start_step,
            best_val_loss,
            train_cfg,
            model_cfg,
            scaler if use_fp16_scaler else None,
            dataset_fingerprint=dataset_fp,
            val_fingerprint=val_fp,
            tokenizer_fingerprint=tok_fp,
            patience_left=patience_left,
            micro_batches_seen=micro_batches_seen,
        )
        eval_reports["before"] = run_benchmarks(
            checkpoint=tmp_eval, device=str(device)
        )
        write_json(pre_path, eval_reports["before"])
        tmp_eval.unlink(missing_ok=True)
        _empty_cuda_cache()

    writer = SummaryWriter(log_dir=str(log_dir))
    counts = model.param_count()
    print("Parameter count (unique):", counts["unique"])
    writer.add_scalar("model/unique_params", counts["unique"], start_step)
    writer.add_text("dataset/fingerprint", dataset_fp, start_step)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        print("GPU:", torch.cuda.get_device_name(device))
        print("BF16 supported:", torch.cuda.is_bf16_supported())

    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = start_step
    micro = 0
    running_loss = 0.0
    tokens_seen = 0
    window_start = time.perf_counter()
    train_start = time.perf_counter()
    train_iter = iter(train_loader)
    stopped_early = False
    recent_step_times: list[float] = []

    # Advance dataloader so resume does not re-consume early micro-batches.
    if micro_batches_seen > 0 and len(train_loader) > 0:
        skip = micro_batches_seen % max(len(train_loader), 1)
        print(f"Skipping {skip} dataloader batches to align resume position")
        for _ in range(skip):
            try:
                next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                next(train_iter)

    interrupted = False
    try:
        while step < train_cfg.max_steps:
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)
            micro_batches_seen += 1

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            lr = cosine_with_warmup(
                step,
                train_cfg.warmup_steps,
                train_cfg.max_steps,
                train_cfg.learning_rate,
                train_cfg.min_learning_rate,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_autocast
            ):
                out = model(x, labels=y)
                loss = out["loss"] / train_cfg.gradient_accumulation_steps

            if use_fp16_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(loss.item()) * train_cfg.gradient_accumulation_steps
            tokens_seen += y.numel()
            micro += 1

            if micro < train_cfg.gradient_accumulation_steps:
                continue

            if use_fp16_scaler:
                scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), train_cfg.max_grad_norm
            )

            if use_fp16_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            step += 1
            micro = 0

            elapsed = max(time.perf_counter() - window_start, 1e-8)
            recent_step_times.append(elapsed)
            if len(recent_step_times) > 50:
                recent_step_times.pop(0)
            tokens_per_sec = tokens_seen / elapsed
            avg_loss = running_loss / train_cfg.gradient_accumulation_steps
            steps_left = train_cfg.max_steps - step
            mean_step = sum(recent_step_times) / len(recent_step_times)
            eta_sec = steps_left * mean_step

            writer.add_scalar("train/loss", avg_loss, step)
            writer.add_scalar("train/lr", lr, step)
            writer.add_scalar("train/tokens_per_sec", tokens_per_sec, step)
            writer.add_scalar("train/grad_norm", float(grad_norm), step)
            writer.add_scalar("train/epoch_frac", step / max(train_cfg.max_steps, 1), step)
            writer.add_scalar("train/eta_hours", eta_sec / 3600.0, step)

            vram = peak = None
            if device.type == "cuda":
                vram = torch.cuda.memory_allocated(device) / (1024**3)
                peak = torch.cuda.max_memory_allocated(device) / (1024**3)
                writer.add_scalar("system/vram_allocated_gb", vram, step)
                writer.add_scalar("system/vram_peak_gb", peak, step)
                writer.add_scalar(
                    "system/vram_reserved_gb",
                    torch.cuda.memory_reserved(device) / (1024**3),
                    step,
                )

            try:
                from ai_engine.llm_training_monitor import write_live_status

                write_live_status(
                    ckpt_dir,
                    {
                        "step": step,
                        "max_steps": train_cfg.max_steps,
                        "train_loss": avg_loss,
                        "tokens_per_sec": tokens_per_sec,
                        "eta_sec": eta_sec,
                        "eta_human": format_eta(eta_sec),
                        "lr": lr,
                        "vram_gb": vram,
                        "status": "running",
                    },
                )
            except Exception:
                pass

            msg = (
                f"step {step}/{train_cfg.max_steps} ({100 * step / train_cfg.max_steps:.1f}%) "
                f"loss={avg_loss:.4f} lr={lr:.2e} tok/s={tokens_per_sec:.0f} "
                f"eta={format_eta(eta_sec)}"
            )
            if vram is not None:
                msg += f" vram={vram:.2f}/{peak:.2f}GB"
            print(msg)

            running_loss = 0.0
            tokens_seen = 0
            window_start = time.perf_counter()

            if step % train_cfg.eval_interval == 0 or step == train_cfg.max_steps:
                metrics = evaluate(
                    model,
                    val_loader,
                    device,
                    precision=train_cfg.precision,
                    max_batches=2 if smoke else None,
                )
                for key, value in metrics.items():
                    writer.add_scalar(f"val/{key}", value, step)
                print(
                    f"eval step={step} val_loss={metrics['val_loss']:.4f} "
                    f"ppl={metrics['perplexity']:.2f} "
                    f"tok/s={metrics['tokens_per_sec']:.0f}"
                )
                try:
                    from ai_engine.llm_training_monitor import write_live_status

                    write_live_status(
                        ckpt_dir,
                        {
                            "step": step,
                            "max_steps": train_cfg.max_steps,
                            "train_loss": avg_loss,
                            "val_loss": metrics["val_loss"],
                            "perplexity": metrics["perplexity"],
                            "tokens_per_sec": tokens_per_sec,
                            "eta_sec": eta_sec,
                            "eta_human": format_eta(eta_sec),
                            "vram_gb": vram,
                            "status": "running",
                        },
                    )
                except Exception:
                    pass

                if metrics["val_loss"] < best_val_loss - 1e-4:
                    best_val_loss = metrics["val_loss"]
                    patience_left = train_cfg.early_stopping_patience
                    save_checkpoint(
                        ckpt_dir / "best.pt",
                        model,
                        optimizer,
                        step,
                        best_val_loss,
                        train_cfg,
                        model_cfg,
                        scaler if use_fp16_scaler else None,
                        dataset_fingerprint=dataset_fp,
                        val_fingerprint=val_fp,
                        tokenizer_fingerprint=tok_fp,
                        patience_left=patience_left,
                        micro_batches_seen=micro_batches_seen,
                    )
                else:
                    patience_left -= 1
                    if patience_left <= 0:
                        print(f"Early stopping at step {step}")
                        stopped_early = True
                        break

            if step % train_cfg.save_interval == 0 or step == train_cfg.max_steps:
                save_checkpoint(
                    ckpt_dir / "last.pt",
                    model,
                    optimizer,
                    step,
                    best_val_loss,
                    train_cfg,
                    model_cfg,
                    scaler if use_fp16_scaler else None,
                    dataset_fingerprint=dataset_fp,
                    val_fingerprint=val_fp,
                    tokenizer_fingerprint=tok_fp,
                    patience_left=patience_left,
                    micro_batches_seen=micro_batches_seen,
                )
                _empty_cuda_cache()

            if stopped_early:
                break

    except KeyboardInterrupt:
        interrupted = True
        print(f"KeyboardInterrupt at step {step}; saving interrupt checkpoint...")
        save_checkpoint(
            ckpt_dir / "interrupt.pt",
            model,
            optimizer,
            step,
            best_val_loss,
            train_cfg,
            model_cfg,
            scaler if use_fp16_scaler else None,
            dataset_fingerprint=dataset_fp,
            val_fingerprint=val_fp,
            tokenizer_fingerprint=tok_fp,
            patience_left=patience_left,
            micro_batches_seen=micro_batches_seen,
            extra={"interrupted": True},
        )
        save_checkpoint(
            ckpt_dir / "last.pt",
            model,
            optimizer,
            step,
            best_val_loss,
            train_cfg,
            model_cfg,
            scaler if use_fp16_scaler else None,
            dataset_fingerprint=dataset_fp,
            val_fingerprint=val_fp,
            tokenizer_fingerprint=tok_fp,
            patience_left=patience_left,
            micro_batches_seen=micro_batches_seen,
            extra={"interrupted": True},
        )
        print(f"Saved {ckpt_dir / 'interrupt.pt'} and last.pt")

    writer.close()

    summary = {
        "steps": step,
        "best_val_loss": best_val_loss,
        "unique_params": counts["unique"],
        "stopped_early": stopped_early,
        "interrupted": interrupted,
        "checkpoint_dir": str(ckpt_dir),
        "dataset_fingerprint": dataset_fp,
        "val_fingerprint": val_fp,
        "tokenizer_fingerprint": tok_fp,
        "elapsed_sec": time.perf_counter() - train_start,
    }
    if device.type == "cuda":
        summary["peak_vram_gb"] = torch.cuda.max_memory_allocated(device) / (1024**3)

    if eval_after and not smoke:
        from ai_engine.llm_v3.eval_benchmarks import run_benchmarks

        best_path = ckpt_dir / "best.pt"
        eval_ckpt = best_path if best_path.is_file() else ckpt_dir / "last.pt"
        if eval_ckpt.is_file():
            eval_reports["after"] = run_benchmarks(
                checkpoint=eval_ckpt, device=str(device)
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
        _empty_cuda_cache()
    if eval_reports:
        summary["eval_reports"] = {k: True for k in eval_reports}

    with open(ckpt_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Training summary:", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NeuralForge LLM v3 pretraining")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--extend-steps",
        type=int,
        default=None,
        help="When resuming, train this many additional optimizer steps",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--hq", action="store_true", help="Use datasets/llm_v3_hq")
    parser.add_argument("--no-memmap", action="store_true")
    parser.add_argument(
        "--allow-fingerprint-mismatch",
        action="store_true",
        help="Warn instead of failing when dataset fingerprint differs",
    )
    parser.add_argument(
        "--accept-new-corpus",
        action="store_true",
        help=(
            "Intentional continued pretraining on an expanded corpus: "
            "skip fingerprint fail and store the new fingerprint in future checkpoints"
        ),
    )
    parser.add_argument("--eval-before", action="store_true")
    parser.add_argument("--no-eval-after", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_cfg = TrainingConfig()
    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.device is not None:
        train_cfg.device = args.device

    train(
        train_cfg=train_cfg,
        resume=args.resume,
        smoke=args.smoke,
        extend_max_steps=args.extend_steps,
        prefer_memmap=not args.no_memmap,
        hq=args.hq,
        strict_fingerprint=not args.allow_fingerprint_mismatch,
        accept_new_corpus=args.accept_new_corpus,
        eval_before=args.eval_before,
        eval_after=not args.no_eval_after,
    )
