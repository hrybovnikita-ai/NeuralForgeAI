from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets" / "llm_v3"
MODEL_DIR = ROOT / "models" / "llm_v3"


def file_fingerprint(path: Path, chunk_size: int = 1024 * 1024) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    digest.update(str(path.resolve()).encode("utf-8"))
    digest.update(str(path.stat().st_size).encode("utf-8"))
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def dataset_fingerprint(paths: list[Path], tokenizer_path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(file_fingerprint(tokenizer_path).encode("utf-8"))
    for path in paths:
        digest.update(file_fingerprint(path).encode("utf-8"))
    return digest.hexdigest()


class NeuralForgeDataset(Dataset):
    """In-memory token dataset built from JSONL documents."""

    def __init__(self, file_path, tokenizer_path, seq_len=1024):
        if seq_len < 1:
            raise ValueError("seq_len must be positive")

        self.seq_len = seq_len
        self.source_path = Path(file_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))

        self.bos_id = self.tokenizer.token_to_id("<BOS>")
        self.eos_id = self.tokenizer.token_to_id("<EOS>")
        if self.bos_id is None or self.eos_id is None:
            raise ValueError("Missing special tokens")

        tokens: list[int] = []
        with open(self.source_path, encoding="utf-8") as file:
            for line in tqdm(file, desc=f"Encoding {self.source_path.name}"):
                document = json.loads(line)
                ids = self.tokenizer.encode(document["text"]).ids
                tokens.extend([self.bos_id] + ids + [self.eos_id])

        self.tokens = torch.tensor(tokens, dtype=torch.long)
        if len(self.tokens) <= self.seq_len:
            raise ValueError("Dataset is too small")

        self.fingerprint = dataset_fingerprint(
            [self.source_path], self.tokenizer_path
        )

    def __len__(self):
        return (len(self.tokens) - 1) // self.seq_len

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.seq_len
        end = start + self.seq_len
        x = self.tokens[start:end]
        y = self.tokens[start + 1 : end + 1]
        return x, y

    def statistics(self):
        return {
            "total_tokens": len(self.tokens),
            "total_samples": len(self),
            "sequence_length": self.seq_len,
            "vocab_size": self.tokenizer.get_vocab_size(),
            "fingerprint": self.fingerprint,
        }


class MemmapTokenDataset(Dataset):
    """Memory-mapped token storage for large corpora."""

    def __init__(self, memmap_dir: str | Path, seq_len: int = 1024):
        if seq_len < 1:
            raise ValueError("seq_len must be positive")

        self.seq_len = seq_len
        self.memmap_dir = Path(memmap_dir)
        meta_path = self.memmap_dir / "meta.json"
        bin_path = self.memmap_dir / "tokens.bin"
        if not meta_path.exists() or not bin_path.exists():
            raise FileNotFoundError(f"Missing memmap artifacts in {self.memmap_dir}")

        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.fingerprint = self.meta["fingerprint"]
        n_tokens = int(self.meta["num_tokens"])
        self.tokens = np.memmap(
            bin_path, dtype=np.int32, mode="r", shape=(n_tokens,)
        )
        if n_tokens <= self.seq_len:
            raise ValueError("Memmap dataset is too small")

    def __len__(self):
        return (len(self.tokens) - 1) // self.seq_len

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.seq_len
        end = start + self.seq_len
        x = torch.from_numpy(np.array(self.tokens[start:end], dtype=np.int64))
        y = torch.from_numpy(np.array(self.tokens[start + 1 : end + 1], dtype=np.int64))
        return x, y

    def statistics(self):
        return {
            "total_tokens": int(self.meta["num_tokens"]),
            "total_samples": len(self),
            "sequence_length": self.seq_len,
            "vocab_size": self.meta.get("vocab_size"),
            "fingerprint": self.fingerprint,
            "source_files": self.meta.get("source_files", []),
        }

    @staticmethod
    def validate_fingerprint(memmap_dir: Path, expected: str | None = None) -> str:
        meta = json.loads((Path(memmap_dir) / "meta.json").read_text(encoding="utf-8"))
        current = meta["fingerprint"]
        if expected is not None and current != expected:
            raise ValueError(
                f"Dataset fingerprint mismatch: checkpoint={expected[:12]}... "
                f"current={current[:12]}..."
            )
        return current


def build_memmap_from_jsonl(
    jsonl_path: Path,
    tokenizer_path: Path,
    output_dir: Path,
    dtype=np.int32,
) -> dict:
    """Tokenize JSONL into a reusable memory-mapped token file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    bos_id = tokenizer.token_to_id("<BOS>")
    eos_id = tokenizer.token_to_id("<EOS>")
    if bos_id is None or eos_id is None:
        raise ValueError("Missing special tokens")

    # Pass 1: count tokens
    total = 0
    docs = 0
    with open(jsonl_path, encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Counting {jsonl_path.name}"):
            text = json.loads(line)["text"]
            total += 2 + len(tokenizer.encode(text).ids)
            docs += 1

    bin_path = output_dir / "tokens.bin"
    mmap = np.memmap(bin_path, dtype=dtype, mode="w+", shape=(total,))
    cursor = 0
    with open(jsonl_path, encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Writing memmap {jsonl_path.name}"):
            text = json.loads(line)["text"]
            ids = [bos_id] + tokenizer.encode(text).ids + [eos_id]
            arr = np.asarray(ids, dtype=dtype)
            mmap[cursor : cursor + len(arr)] = arr
            cursor += len(arr)
    mmap.flush()
    del mmap

    fp = dataset_fingerprint([Path(jsonl_path)], Path(tokenizer_path))
    meta = {
        "num_tokens": total,
        "num_documents": docs,
        "dtype": str(dtype),
        "vocab_size": tokenizer.get_vocab_size(),
        "tokenizer_path": str(Path(tokenizer_path).resolve()),
        "source_files": [str(Path(jsonl_path).resolve())],
        "fingerprint": fp,
    }
    (output_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return meta


if __name__ == "__main__":
    tokenizer_path = MODEL_DIR / "tokenizer.json"

    train_dataset = NeuralForgeDataset(
        DATA_DIR / "train.jsonl",
        tokenizer_path,
        seq_len=1024,
    )
    validation_dataset = NeuralForgeDataset(
        DATA_DIR / "validation.jsonl",
        tokenizer_path,
        seq_len=1024,
    )

    print("\nTraining:", train_dataset.statistics())
    print("Validation:", validation_dataset.statistics())

    x, y = train_dataset[0]
    print("\nInput shape:", x.shape)
    print("Target shape:", y.shape)
    assert x.shape == y.shape == (1024,)
    assert torch.equal(x[1:], y[:-1])
    print("Dataset tests passed!")
