"""Real-context GPU benchmark for NeuralForge LLM v3 (no full pretraining)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from ai_engine.llm_v3.config import ModelConfig, TrainingConfig
from ai_engine.llm_v3.dataset import DATA_DIR, MODEL_DIR, ROOT, NeuralForgeDataset
from ai_engine.llm_v3.model import NeuralForgeLLMV3


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


@torch.no_grad()
def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_benchmark(
    warmup_steps: int = 2,
    measure_steps: int = 6,
    batch_size: int = 2,
    grad_accum: int = 16,
    seq_len: int = 1024,
    max_steps_for_eta: int = 10000,
) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this benchmark")

    device = torch.device("cuda")
    model_cfg = ModelConfig(max_seq_len=seq_len)
    train_cfg = TrainingConfig(
        batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        precision="bf16",
        gradient_checkpointing=True,
        max_steps=max_steps_for_eta,
    )

    tokenizer_path = MODEL_DIR / "tokenizer.json"
    # Prefer memmap if present; otherwise jsonl (may take a minute to encode)
    memmap_train = DATA_DIR / "memmap" / "train"
    if (memmap_train / "tokens.bin").exists():
        from ai_engine.llm_v3.dataset import MemmapTokenDataset

        ds = MemmapTokenDataset(memmap_train, seq_len=seq_len)
    else:
        ds = NeuralForgeDataset(DATA_DIR / "train.jsonl", tokenizer_path, seq_len=seq_len)

    if len(ds) < batch_size:
        raise RuntimeError("Dataset too small for benchmark batch size")

    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=True, drop_last=True, pin_memory=True
    )
    data_iter = iter(loader)

    model = NeuralForgeLLMV3(model_cfg).to(device)
    model.enable_gradient_checkpointing(True)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    def one_optimizer_step() -> float:
        nonlocal data_iter
        optimizer.zero_grad(set_to_none=True)
        micro_loss = 0.0
        for _ in range(grad_accum):
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                x, y = next(data_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(x, labels=y)["loss"] / grad_accum
            loss.backward()
            micro_loss += float(loss.item()) * grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.max_grad_norm)
        optimizer.step()
        return micro_loss / grad_accum

    print(
        f"Benchmark config: seq={seq_len} bs={batch_size} accum={grad_accum} "
        f"bf16 + grad_checkpoint | params={model.param_count()['unique']:,}"
    )

    for i in range(warmup_steps):
        loss = one_optimizer_step()
        print(f"warmup {i + 1}/{warmup_steps} loss={loss:.4f}")

    torch.cuda.reset_peak_memory_stats(device)
    _sync()
    t0 = time.perf_counter()
    tokens = 0
    losses = []
    for i in range(measure_steps):
        loss = one_optimizer_step()
        losses.append(loss)
        tokens += batch_size * seq_len * grad_accum
        print(f"measure {i + 1}/{measure_steps} loss={loss:.4f}")
    _sync()
    elapsed = time.perf_counter() - t0

    tokens_per_sec = tokens / max(elapsed, 1e-8)
    steps_per_sec = measure_steps / max(elapsed, 1e-8)
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3)
    allocated = torch.cuda.memory_allocated(device) / (1024**3)
    eta_seconds = max_steps_for_eta / max(steps_per_sec, 1e-8)

    result = {
        "device": torch.cuda.get_device_name(device),
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "seq_len": seq_len,
        "batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "unique_params": model.param_count()["unique"],
        "warmup_steps": warmup_steps,
        "measure_steps": measure_steps,
        "tokens_measured": tokens,
        "elapsed_sec": elapsed,
        "tokens_per_sec": tokens_per_sec,
        "optimizer_steps_per_sec": steps_per_sec,
        "avg_train_loss": sum(losses) / len(losses),
        "peak_vram_gb": peak_vram,
        "allocated_vram_gb": allocated,
        "eta_for_max_steps_sec": eta_seconds,
        "eta_for_max_steps_human": format_duration(eta_seconds),
        "max_steps_for_eta": max_steps_for_eta,
    }

    out_dir = ROOT / "models" / "llm_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "benchmark_1024.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Wrote {out_path}")
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument("--measure-steps", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--max-steps-for-eta", type=int, default=10000)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
        max_steps_for_eta=args.max_steps_for_eta,
    )
