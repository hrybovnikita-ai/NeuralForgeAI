"""Response-only SFT with resumable epoch-boundary checkpoints."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ai_engine.nlp.llm_v2 import NeuralForgeLLMV2
from ai_engine.nlp.instruction_dataset import (
    InstructionDataset, prepare_instruction_datasets, IGNORE_INDEX,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
BASE_MODEL = MODEL_DIR / "llm_v2_model.pt"
TOKENIZER_PATH = MODEL_DIR / "llm_v2_tokenizer.json"
DEFAULT_DATA = ROOT / "datasets/instructions/dolly_5000_256"


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_save(state, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in loader:
        inputs, labels = batch["input_ids"].to(device), batch["labels"].to(device)
        logits = model(inputs)
        loss = criterion(logits.flatten(0, 1), labels.flatten())
        tokens = (labels != IGNORE_INDEX).sum().item()
        total_loss += loss.item() * tokens
        total_tokens += tokens
    if not total_tokens or not math.isfinite(total_loss):
        raise ValueError("Evaluation requires finite loss and response tokens")
    return total_loss / total_tokens


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--base-checkpoint", type=Path, default=BASE_MODEL)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--checkpoint-name", default="dolly_5000_256_sft")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--scheduler", choices=["cosine", "linear", "constant"], default="cosine")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cpu-threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--smoke", action="store_true", help="One epoch, at most 4 train/validation samples; full test split")
    parser.add_argument("--stop-after-epochs", type=int, help="Pause at an epoch boundary without changing the schedule")
    return parser


def train(args):
    for name in ("epochs", "batch_size", "seq_len", "gradient_accumulation_steps", "patience", "cpu_threads", "log_every"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if (not all(math.isfinite(v) for v in (args.lr, args.weight_decay, args.max_grad_norm, args.min_delta))
            or args.lr <= 0 or args.max_grad_norm <= 0 or min(args.weight_decay, args.min_delta, args.warmup_steps, args.num_workers) < 0):
        raise ValueError("Invalid optimizer, scheduling or loader settings")
    if args.stop_after_epochs is not None and args.stop_after_epochs < 1:
        raise ValueError("stop-after-epochs must be positive")
    if Path(args.checkpoint_name).name != args.checkpoint_name or args.checkpoint_name in ("", ".", ".."):
        raise ValueError("Checkpoint name must be a filename stem")
    if args.smoke:
        args.epochs = 1
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    name = args.checkpoint_name + ("_smoke" if args.smoke else "")
    best_path = (args.output_dir / f"{name}_best.pt").resolve()
    last_path = (args.output_dir / f"{name}_last.pt").resolve()
    if not args.resume and (best_path.exists() or last_path.exists()):
        raise FileExistsError("Output checkpoints already exist; use a new name or --resume")
    if args.resume and args.resume.resolve() != last_path:
        raise ValueError("Resume from this run's last checkpoint, using the same output directory/name")
    source = args.resume or args.base_checkpoint
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    tokenizer_hash = fingerprint(args.tokenizer)
    if checkpoint["fingerprints"].get(args.tokenizer.name) != tokenizer_hash:
        raise ValueError("Tokenizer checkpoint mismatch")
    config = checkpoint["config"]
    if args.seq_len > config["max_seq_len"]:
        raise ValueError("Sequence length exceeds model limit")
    hashes = {split: fingerprint(args.dataset_dir / f"{split}.jsonl") for split in ("train", "validation", "test")}
    train_data, val_data, tokenizer = prepare_instruction_datasets(args.seq_len, args.dataset_dir, args.tokenizer)
    test_data = InstructionDataset(args.dataset_dir / "test.jsonl", tokenizer, args.seq_len)
    if config["vocab_size"] != tokenizer.vocab_size:
        raise ValueError("Tokenizer vocabulary size mismatch")
    # Pre-tokenize once on CPU, validate every sample before any optimization.
    datasets = [[dataset[i] for i in range(len(dataset))] for dataset in (train_data, val_data, test_data)]
    if args.smoke:
        datasets[0], datasets[1] = datasets[0][:4], datasets[1][:4]
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(datasets[0], shuffle=True, generator=generator, **loader_options)
    val_loader = DataLoader(datasets[1], **loader_options)
    test_loader = DataLoader(datasets[2], **loader_options)
    updates_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    total_steps = updates_per_epoch * args.epochs
    settings = {key: getattr(args, key) for key in (
        "epochs", "batch_size", "seq_len", "gradient_accumulation_steps", "lr", "weight_decay",
        "scheduler", "warmup_steps", "max_grad_norm", "patience", "min_delta", "seed", "smoke",
    )}
    settings["device"] = str(device)
    if args.resume:
        if checkpoint.get("dataset_fingerprints") != hashes:
            raise ValueError("Dataset fingerprint mismatch")
        if checkpoint.get("training_settings") != settings:
            raise ValueError("Resume settings mismatch; preserve the original schedule and training settings")
        if not best_path.exists():
            raise FileNotFoundError("Resume requires the accompanying best checkpoint")
    model = NeuralForgeLLMV2(**config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_factor(step):
        if step < args.warmup_steps:
            return (step + 1) / max(1, args.warmup_steps)
        progress = min(1.0, max(0.0, (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)))
        return {"constant": 1.0, "linear": 1 - progress, "cosine": (1 + math.cos(math.pi * progress)) / 2}[args.scheduler]

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    start_epoch, step, best_loss, bad_epochs = 0, 0, float("inf"), 0
    if args.resume:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch, step = checkpoint["epoch"], checkpoint["step"]
        best_loss, bad_epochs = checkpoint["best_validation_loss"], checkpoint["bad_epochs"]
        random.setstate(checkpoint["rng_states"]["python"])
        torch.set_rng_state(checkpoint["rng_states"]["torch"])
        generator.set_state(checkpoint["rng_states"]["loader"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["rng_states"]["cuda"])
    from torch.utils.tensorboard import SummaryWriter
    args.output_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(args.log_dir or ROOT / "runs" / name), purge_step=step + 1 if args.resume else None)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    summed_criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, reduction="sum")
    started, initial_step = time.perf_counter(), step
    print(f"Device: {device}; threads: {args.cpu_threads}; optimizer updates: {total_steps}", flush=True)
    try:
        for epoch in range(start_epoch + 1, args.epochs + 1):
            if bad_epochs >= args.patience:
                break
            model.train()
            optimizer.zero_grad(set_to_none=True)
            total_loss, total_tokens, window_tokens = 0.0, 0, 0
            for batch_index, batch in enumerate(train_loader, 1):
                inputs, labels = batch["input_ids"].to(device), batch["labels"].to(device)
                logits = model(inputs)
                loss = summed_criterion(logits.flatten(0, 1), labels.flatten())
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                tokens = (labels != IGNORE_INDEX).sum().item()
                loss.backward()
                total_loss += loss.item()
                total_tokens += tokens
                window_tokens += tokens
                if batch_index % args.gradient_accumulation_steps == 0 or batch_index == len(train_loader):
                    # Normalize by actual response tokens, including the partial final window.
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.div_(window_tokens)
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm, error_if_nonfinite=True)
                    lr = optimizer.param_groups[0]["lr"]
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    window_tokens = 0
                    step += 1
                    elapsed = time.perf_counter() - started
                    eta = elapsed / (step - initial_step) * (total_steps - step)
                    for tag, value in {"Loss/step": total_loss / total_tokens, "Optimizer/lr": lr, "Optimizer/grad_norm": norm.item(), "Progress/eta_seconds": eta, "Progress/updates_per_second": (step - initial_step) / elapsed}.items():
                        writer.add_scalar(tag, value, step)
                    if step % args.log_every == 0 or batch_index == len(train_loader):
                        print(f"Epoch {epoch}/{args.epochs} | update {step}/{total_steps} | loss {total_loss / total_tokens:.4f} | ETA {eta:.0f}s", flush=True)
            val_loss = evaluate(model, val_loader, criterion, device)
            improved = val_loss < best_loss - args.min_delta
            best_loss, bad_epochs = (val_loss, 0) if improved else (best_loss, bad_epochs + 1)
            for tag, value in {"Loss/train": total_loss / total_tokens, "Loss/validation": val_loss, "Perplexity/validation": math.exp(min(val_loss, 100))}.items():
                writer.add_scalar(tag, value, step)
            state = {
                "format_version": 2, "epoch": epoch, "step": step, "config": config,
                "base_step": checkpoint.get("base_step", checkpoint.get("step", 0)),
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(), "training_settings": settings,
                "fingerprints": {args.tokenizer.name: tokenizer_hash}, "dataset_fingerprints": hashes,
                "dataset_dir": str(args.dataset_dir.resolve()), "seq_len": args.seq_len,
                "validation_loss": val_loss, "best_validation_loss": best_loss, "bad_epochs": bad_epochs,
                "rng_states": {"python": random.getstate(), "torch": torch.get_rng_state(), "loader": generator.get_state(),
                               "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []},
            }
            if improved:
                atomic_save(state, best_path)
            atomic_save(state, last_path)
            writer.flush()
            print(f"Validation loss: {val_loss:.4f}; best: {best_loss:.4f}; stale epochs: {bad_epochs}", flush=True)
            if args.stop_after_epochs and epoch - start_epoch >= args.stop_after_epochs:
                return {"paused": True, "last_checkpoint": str(last_path)}
        best = torch.load(best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(best["model_state_dict"])
        test_loss = evaluate(model, test_loader, criterion, device)
        report = {"checkpoint": str(best_path), "split": "test", "samples": len(datasets[2]),
                  "loss": test_loss, "perplexity": math.exp(min(test_loss, 100)), "dataset_fingerprints": hashes}
        writer.add_scalar("Loss/test", test_loss, step)
        writer.add_scalar("Perplexity/test", report["perplexity"], step)
        report_path = args.output_dir / f"{name}_test.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        return report
    finally:
        writer.close()


if __name__ == "__main__":
    train(build_parser().parse_args())
