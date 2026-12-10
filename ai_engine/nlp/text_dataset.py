from pathlib import Path
import torch
from torch.utils.data import Dataset
from ai_engine.nlp.bpe_tokenizer import NeuralForgeBPETokenizer


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets/text"
TOKENIZER_PATH = ROOT / "models/llm_v2_tokenizer.json"


class TextDataset(Dataset):
    def __init__(self, tokens, seq_len=128):
        self.tokens = torch.tensor(
            tokens, dtype=torch.long
        )
        self.seq_len = seq_len
        if len(self.tokens) <= seq_len:
            raise ValueError("Dataset is too small")

    def __len__(self):
        return len(self.tokens) - self.seq_len

    def __getitem__(self, index):
        x = self.tokens[
            index:index + self.seq_len
        ]
        y = self.tokens[
            index + 1:index + self.seq_len + 1
        ]
        return x, y


def prepare_datasets(seq_len=128, vocab_size=4096):
    text = (DATA_DIR / "corpus.txt").read_text(
        encoding="utf-8"
    )
    split = int(len(text) * 0.9)
    train_text = text[:split]
    val_text = text[split:]
    train_path = DATA_DIR / "v2_train.txt"
    val_path = DATA_DIR / "v2_validation.txt"
    train_path.write_text(
        train_text, encoding="utf-8"
    )
    val_path.write_text(
        val_text, encoding="utf-8"
    )

    tokenizer = NeuralForgeBPETokenizer()
    tokenizer.train(
        [train_path],
        vocab_size=vocab_size
    )

    tokenizer.save(TOKENIZER_PATH)

    train_tokens = tokenizer.encode(train_text)
    val_tokens = tokenizer.encode(val_text)

    train_dataset = TextDataset(
        train_tokens, seq_len
    )

    val_dataset = TextDataset(
        val_tokens, seq_len
    )

    print("Vocabulary:", tokenizer.vocab_size)
    print("Train tokens:", len(train_tokens))
    print("Validation tokens:", len(val_tokens))
    print("Train samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    return train_dataset, val_dataset, tokenizer


if __name__ == "__main__":
    train, val, tokenizer = prepare_datasets()
    x, y = train[0]
    print("Input shape:", x.shape)
    print("Target shape:", y.shape)

    print("Dataset test passed!")