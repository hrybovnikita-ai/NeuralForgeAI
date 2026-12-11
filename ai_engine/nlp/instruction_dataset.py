import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from ai_engine.nlp.bpe_tokenizer import NeuralForgeBPETokenizer
from ai_engine.nlp.chat_template import ChatTemplate


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "datasets" / "instructions"
TOKENIZER_PATH = ROOT / "models" / "llm_v2_tokenizer.json"

IGNORE_INDEX = -100


class InstructionDataset(Dataset):

    def __init__(self, file_path, tokenizer, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    self.samples.append(json.loads(line))

        if not self.samples:
            raise ValueError("Instruction dataset is empty")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        prompt = ChatTemplate.format_prompt(
            user=sample["instruction"],
            system=sample.get("system")
        )

        prompt_ids = [
            self.tokenizer.bos_id
        ] + self.tokenizer.encode(prompt)

        response_ids = self.tokenizer.encode(
            " " + sample["response"]
        ) + [self.tokenizer.eos_id]

        tokens = prompt_ids + response_ids

        if len(tokens) > self.max_length + 1:
            raise ValueError(
                "Sample exceeds maximum sequence length"
            )

        labels = (
            [IGNORE_INDEX] * len(prompt_ids)
            + response_ids
        )

        padding_length = self.max_length + 1 - len(tokens)

        tokens += [
            self.tokenizer.pad_id
        ] * padding_length

        labels += [
            IGNORE_INDEX
        ] * padding_length

        return {
            "input_ids": torch.tensor(
                tokens[:-1], dtype=torch.long
            ),
            "labels": torch.tensor(
                labels[1:], dtype=torch.long
            )
        }


def prepare_instruction_datasets(max_length=128, data_dir=DATA_DIR,
                                 tokenizer_path=TOKENIZER_PATH):

    tokenizer = NeuralForgeBPETokenizer()
    tokenizer.load(tokenizer_path)
    data_dir = Path(data_dir)

    train_dataset = InstructionDataset(
        data_dir / "train.jsonl",
        tokenizer,
        max_length
    )

    val_dataset = InstructionDataset(
        data_dir / "validation.jsonl",
        tokenizer,
        max_length
    )

    print("Vocabulary:", tokenizer.vocab_size)
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    return train_dataset, val_dataset, tokenizer


if __name__ == "__main__":

    train, val, tokenizer = prepare_instruction_datasets()

    sample = train[0]

    print("Input shape:", sample["input_ids"].shape)
    print("Labels shape:", sample["labels"].shape)

    response_tokens = sample["labels"][
        sample["labels"] != IGNORE_INDEX
    ]

    print(
        "Target response:",
        tokenizer.decode(response_tokens.tolist())
    )

    assert sample["input_ids"].shape == (128,)
    assert sample["labels"].shape == (128,)
    assert len(response_tokens) > 0

    print("Instruction Dataset test passed!")
