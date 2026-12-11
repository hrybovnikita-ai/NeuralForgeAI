import argparse
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from ai_engine.nlp.llm_v2 import NeuralForgeLLMV2
from ai_engine.nlp.instruction_dataset import (
    prepare_instruction_datasets,
    IGNORE_INDEX
)


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models"

BASE_MODEL = MODEL_DIR / "llm_v2_model.pt"
SFT_MODEL = MODEL_DIR / "llm_v2_sft_model.pt"
TOKENIZER_PATH = MODEL_DIR / "llm_v2_tokenizer.json"


@torch.inference_mode()
def evaluate(model, loader, criterion, device):

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    for batch in loader:

        inputs = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        logits = model(inputs)

        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1)
        )

        tokens = (labels != IGNORE_INDEX).sum().item()

        total_loss += loss.item() * tokens
        total_tokens += tokens

    return total_loss / max(total_tokens, 1)


def train(args):

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    checkpoint = torch.load(
        BASE_MODEL,
        map_location="cpu",
        weights_only=True
    )

    fingerprint = hashlib.sha256(
        TOKENIZER_PATH.read_bytes()
    ).hexdigest()

    expected = checkpoint["fingerprints"][
        TOKENIZER_PATH.name
    ]

    if fingerprint != expected:
        raise ValueError("Tokenizer checkpoint mismatch")

    config = checkpoint["config"]

    if args.seq_len > config["max_seq_len"]:
        raise ValueError("Sequence length exceeds model limit")

    train_data, val_data, tokenizer = (
        prepare_instruction_datasets(args.seq_len)
    )

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False
    )

    model = NeuralForgeLLMV2(**config).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("Parameters:", model.count_parameters())
    print("Base checkpoint step:", checkpoint["step"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.01
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=IGNORE_INDEX
    )

    output_path = (
        MODEL_DIR / "llm_v2_sft_smoke_model.pt"
        if args.smoke else SFT_MODEL
    )

    if output_path.exists():
        raise FileExistsError(
            f"Checkpoint already exists: {output_path}"
        )

    log_dir = (
        ROOT / "runs" / "sft_smoke"
        if args.smoke else ROOT / "runs" / "sft"
    )

    writer = SummaryWriter(str(log_dir))

    best_loss = float("inf")
    patience = 0
    global_step = 0

    try:

        for epoch in range(1, args.epochs + 1):

            model.train()

            total_loss = 0.0
            total_tokens = 0

            for batch in train_loader:

                inputs = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)

                optimizer.zero_grad(set_to_none=True)

                logits = model(inputs)

                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1)
                )

                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

                tokens = (
                    labels != IGNORE_INDEX
                ).sum().item()

                total_loss += loss.item() * tokens
                total_tokens += tokens
                global_step += 1

                writer.add_scalar(
                    "Loss/step",
                    loss.item(),
                    global_step
                )

            train_loss = total_loss / max(total_tokens, 1)

            val_loss = evaluate(
                model,
                val_loader,
                criterion,
                device
            )

            if not math.isfinite(val_loss):
                raise RuntimeError("Invalid validation loss")

            perplexity = math.exp(min(val_loss, 100))

            writer.add_scalar(
                "Loss/train", train_loss, epoch
            )

            writer.add_scalar(
                "Loss/validation", val_loss, epoch
            )

            writer.add_scalar(
                "Perplexity/validation",
                perplexity,
                epoch
            )

            print(
                f"Epoch {epoch}/{args.epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Perplexity: {perplexity:.2f}"
            )

            if val_loss < best_loss:

                best_loss = val_loss
                patience = 0

                temporary = output_path.with_suffix(".tmp")

                torch.save(
                    {
                        "epoch": epoch,
                        "step": global_step,
                        "base_step": checkpoint["step"],
                        "config": config,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "fingerprints": {
                            TOKENIZER_PATH.name: fingerprint
                        },
                        "validation_loss": best_loss,
                        "seq_len": args.seq_len
                    },
                    temporary
                )

                temporary.replace(output_path)

                print("Best SFT model saved!")

            else:

                patience += 1

                if patience >= args.patience:
                    print("Early stopping activated")
                    break

    finally:
        writer.close()

    print("\nSFT training completed!")
    print("Best validation loss:", best_loss)
    print("Model saved:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.00005)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if min(args.epochs, args.batch_size,
           args.seq_len, args.patience) < 1 or args.lr <= 0:
        parser.error("Training arguments must be positive")

    train(args)