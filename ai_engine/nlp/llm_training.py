import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from ai_engine.nlp.tokenizer import NeuralForgeTokenizer
from ai_engine.nlp.llm_model import NeuralForgeLLM


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "datasets/text/train.txt"
MODEL_PATH = ROOT / "models/llm_model.pt"
TOKENIZER_PATH = ROOT / "models/llm_tokenizer.json"


def train(steps=300, batch_size=8, seq_len=64):

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Training device: {device}")

    text = DATA_PATH.read_text(encoding="utf-8")

    tokenizer = NeuralForgeTokenizer()
    tokenizer.fit(text)

    data = torch.tensor(
        tokenizer.encode(text),
        dtype=torch.long
    )

    if len(data) <= seq_len:
        raise ValueError("Text dataset is too small")

    config = {
        "vocab_size": tokenizer.vocab_size,
        "d_model": 128,
        "num_heads": 4,
        "num_layers": 4,
        "max_seq_len": 256,
        "dropout": 0.1
    }

    model = NeuralForgeLLM(**config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0003,
        weight_decay=0.01
    )

    criterion = nn.CrossEntropyLoss()

    writer = SummaryWriter(
        str(ROOT / "runs/llm")
    )

    print(f"Vocabulary: {tokenizer.vocab_size}")
    print(f"Dataset tokens: {len(data)}")
    print(f"Parameters: {model.count_parameters()}")

    model.train()

    for step in range(1, steps + 1):

        indices = torch.randint(
            0,
            len(data) - seq_len,
            (batch_size,)
        ).tolist()

        x = torch.stack([
            data[i:i + seq_len]
            for i in indices
        ]).to(device)

        y = torch.stack([
            data[i + 1:i + seq_len + 1]
            for i in indices
        ]).to(device)

        optimizer.zero_grad()

        logits = model(x)

        loss = criterion(
            logits.reshape(-1, tokenizer.vocab_size),
            y.reshape(-1)
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()

        perplexity = math.exp(
            min(loss.item(), 20)
        )

        writer.add_scalar(
            "Loss/Train", loss.item(), step
        )

        writer.add_scalar(
            "Perplexity/Train", perplexity, step
        )

        if step % 10 == 0 or step == 1:

            print(
                f"Step {step}/{steps} | "
                f"Loss: {loss.item():.4f} | "
                f"Perplexity: {perplexity:.2f}"
            )

    MODEL_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    torch.save({
        "model_state_dict": model.state_dict(),
        "config": config
    }, MODEL_PATH)

    tokenizer.save(TOKENIZER_PATH)

    writer.close()

    print("Training completed!")
    print(f"Model saved: {MODEL_PATH}")
    print(f"Tokenizer saved: {TOKENIZER_PATH}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps", type=int, default=300
    )

    parser.add_argument(
        "--batch-size", type=int, default=8
    )

    parser.add_argument(
        "--seq-len", type=int, default=64
    )

    args = parser.parse_args()

    train(
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len
    )