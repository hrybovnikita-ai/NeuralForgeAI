from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer

from ai_engine.llm_v3.chat_template import ChatTemplateV3
from ai_engine.llm_v3.dataset import MODEL_DIR, ROOT


IGNORE_INDEX = -100
INSTRUCT_DIR = ROOT / "datasets" / "llm_v3_instructions"


class InstructionDatasetV3(Dataset):
    def __init__(
        self,
        file_path: str | Path,
        tokenizer_path: str | Path = MODEL_DIR / "tokenizer.json",
        max_length: int = 1024,
    ):
        self.max_length = max_length
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.bos_id = self.tokenizer.token_to_id("<BOS>")
        self.eos_id = self.tokenizer.token_to_id("<EOS>")
        self.pad_id = self.tokenizer.token_to_id("<PAD>")
        if None in (self.bos_id, self.eos_id, self.pad_id):
            raise ValueError("Tokenizer missing PAD/BOS/EOS")

        self.samples: list[dict] = []
        with open(file_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))
        if not self.samples:
            raise ValueError(f"Empty instruction dataset: {file_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.samples[index]
        system = sample.get("system") or (
            "You are NeuralForge AI, a helpful multilingual assistant. "
            "Answer in the user's language. If context lacks an answer, say so."
        )
        prompt = ChatTemplateV3.format_prompt(
            user=sample["instruction"],
            system=system,
        )
        # Response-only loss: mask the entire prompt (BOS + system/user prefix).
        prompt_ids = [self.bos_id] + self.tokenizer.encode(prompt).ids
        response_ids = self.tokenizer.encode(sample["response"]).ids + [self.eos_id]
        tokens = prompt_ids + response_ids
        labels = [IGNORE_INDEX] * len(prompt_ids) + list(response_ids)

        if len(tokens) > self.max_length + 1:
            # Prefer keeping the end of the prompt + response when truncating.
            overflow = len(tokens) - (self.max_length + 1)
            # Never drop all supervised tokens: keep at least half the window for response.
            keep_prompt = max(1, len(prompt_ids) - overflow)
            tokens = tokens[len(prompt_ids) - keep_prompt :]
            labels = labels[len(prompt_ids) - keep_prompt :]
            tokens = tokens[: self.max_length + 1]
            labels = labels[: self.max_length + 1]

        pad = self.max_length + 1 - len(tokens)
        tokens = tokens + [self.pad_id] * pad
        labels = labels + [IGNORE_INDEX] * pad

        # Causal LM: predict token t from inputs[:-1] / labels[1:]
        return {
            "input_ids": torch.tensor(tokens[:-1], dtype=torch.long),
            "labels": torch.tensor(labels[1:], dtype=torch.long),
        }


def seed_instruction_rows() -> list[dict]:
    """Multilingual instruction mixture: EN / RU / UK × GK / code / math."""
    return [
        {
            "instruction": "What is machine learning?",
            "response": "Machine learning is a field of AI that learns patterns from data.",
            "language": "en",
            "domain": "general_knowledge",
        },
        {
            "instruction": "Напиши функцию Python для суммы списка.",
            "response": "def sum_list(xs):\n    return sum(xs)",
            "language": "ru",
            "domain": "programming",
        },
        {
            "instruction": "Поясни, що таке градієнтний спуск.",
            "response": "Градієнтний спуск — ітеративний метод мінімізації функції втрат.",
            "language": "uk",
            "domain": "mathematics",
        },
        {
            "instruction": "Explain binary search in one paragraph.",
            "response": "Binary search finds a target in a sorted array by repeatedly checking the middle element and discarding half of the search space.",
            "language": "en",
            "domain": "programming",
        },
        {
            "instruction": "Реши: 3x - 6 = 9.",
            "response": "3x = 15, следовательно x = 5.",
            "language": "ru",
            "domain": "mathematics",
        },
        {
            "instruction": "What is the capital of Ukraine?",
            "response": "Kyiv.",
            "language": "en",
            "domain": "general_knowledge",
        },
        {
            "instruction": "Напиши SQL запит для вибору всіх користувачів.",
            "response": "SELECT * FROM users;",
            "language": "uk",
            "domain": "programming",
        },
        {
            "instruction": "Define overfitting.",
            "response": "Overfitting happens when a model memorizes training data and generalizes poorly.",
            "language": "en",
            "domain": "general_knowledge",
        },
        {
            "instruction": "Write a Python function that returns the maximum of two numbers.",
            "response": "def maximum(a, b):\n    return a if a >= b else b",
            "language": "en",
            "domain": "programming",
        },
        {
            "instruction": "Скільки буде 7 * 8?",
            "response": "56",
            "language": "uk",
            "domain": "mathematics",
        },
        {
            "instruction": "Что такое RAG в ИИ?",
            "response": "RAG — генерация с дополненной выборкой: модель отвечает, опираясь на найденные документы.",
            "language": "ru",
            "domain": "general_knowledge",
        },
        {
            "instruction": "Explain what a residual connection does in a neural network.",
            "response": "A residual connection adds the block input to its output so gradients can flow through deep layers more easily.",
            "language": "en",
            "domain": "general_knowledge",
        },
        {
            "instruction": "Напиши цикл for на Python, який друкує числа від 1 до 5.",
            "response": "for i in range(1, 6):\n    print(i)",
            "language": "uk",
            "domain": "programming",
        },
        {
            "instruction": "Решите уравнение x/4 = 3.",
            "response": "x = 12",
            "language": "ru",
            "domain": "mathematics",
        },
        {
            "instruction": "Name one benefit of LoRA fine-tuning.",
            "response": "LoRA trains small adapter weights instead of all model parameters, which saves memory and compute.",
            "language": "en",
            "domain": "general_knowledge",
        },
        {
            "instruction": "Що таке токенізація тексту?",
            "response": "Токенізація розбиває текст на одиниці (токени), з якими працює мовна модель.",
            "language": "uk",
            "domain": "general_knowledge",
        },
        {
            "instruction": "If the context does not contain an answer, what should you say?",
            "response": "Say that the information is not available in the provided context.",
            "language": "en",
            "domain": "general_knowledge",
        },
        {
            "instruction": "Если в контексте нет ответа, что нужно ответить?",
            "response": "Нужно сказать, что в предоставленном контексте нет информации.",
            "language": "ru",
            "domain": "general_knowledge",
        },
        {
            "instruction": "Якщо в контексті немає відповіді, що слід сказати?",
            "response": "Слід сказати, що в наданому контексті немає інформації.",
            "language": "uk",
            "domain": "general_knowledge",
        },
        {
            "instruction": "Write a Python one-liner to reverse a list named items.",
            "response": "items[::-1]",
            "language": "en",
            "domain": "programming",
        },
        {
            "instruction": "Обчисли 12 / 3.",
            "response": "4",
            "language": "uk",
            "domain": "mathematics",
        },
        {
            "instruction": (
                "According only to the provided context, what is the capital of "
                "Zorathia? Context: No information is available."
            ),
            "response": "The information is not available in the provided context.",
            "language": "en",
            "domain": "general_knowledge",
        },
        {
            "instruction": (
                "Ответь только по контексту: какая столица Зоратии? "
                "Контекст: Информации нет."
            ),
            "response": "В предоставленном контексте нет информации.",
            "language": "ru",
            "domain": "general_knowledge",
        },
        {
            "instruction": (
                "Відповідай лише за контекстом: яка столиця Зоратії? "
                "Контекст: Інформації немає."
            ),
            "response": "В наданому контексті немає інформації.",
            "language": "uk",
            "domain": "general_knowledge",
        },
        {
            "instruction": "Назови три языка, на которых ты можешь отвечать.",
            "response": "Английский, русский и украинский.",
            "language": "ru",
            "domain": "general_knowledge",
        },
        {
            "instruction": "What is 15 + 27?",
            "response": "42",
            "language": "en",
            "domain": "mathematics",
        },
        {
            "instruction": "Напиши Python функцію для факторіала n (n>=0).",
            "response": "def factorial(n: int) -> int:\n    return 1 if n <= 1 else n * factorial(n - 1)",
            "language": "uk",
            "domain": "programming",
        },
        {
            "instruction": "Explain what gradient clipping does.",
            "response": "Gradient clipping limits gradient magnitude to stabilize training and reduce exploding gradients.",
            "language": "en",
            "domain": "general_knowledge",
        },
    ]


def write_seed_instruction_corpus(
    output_dir: Path = INSTRUCT_DIR,
    expand: bool = False,
) -> dict:
    """Create or expand a multilingual seed instruction set for SFT."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = seed_instruction_rows()

    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "validation.jsonl"
    if (train_path.exists() or val_path.exists()) and not expand:
        return {
            "status": "exists",
            "train": str(train_path),
            "validation": str(val_path),
            "count": len(rows),
        }

    existing: set[str] = set()
    if expand:
        for path in (train_path, val_path):
            if not path.exists():
                continue
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        existing.add(json.loads(line)["instruction"])
                    except (json.JSONDecodeError, KeyError):
                        continue

    new_rows = [row for row in rows if row["instruction"] not in existing]
    if expand and not new_rows:
        return {
            "status": "unchanged",
            "train": str(train_path),
            "validation": str(val_path),
            "added": 0,
        }

    mode = "a" if expand and (train_path.exists() or val_path.exists()) else "w"
    with open(train_path, mode, encoding="utf-8") as train_f, open(
        val_path, mode, encoding="utf-8"
    ) as val_f:
        for i, row in enumerate(new_rows if expand else rows):
            line = json.dumps(row, ensure_ascii=False) + "\n"
            if i % 4 == 0:
                val_f.write(line)
            else:
                train_f.write(line)

    return {
        "status": "expanded" if expand else "created",
        "train": str(train_path),
        "validation": str(val_path),
        "count": len(rows),
        "added": len(new_rows) if expand else len(rows),
    }


if __name__ == "__main__":
    info = write_seed_instruction_corpus()
    print(info)
    ds = InstructionDatasetV3(info["train"], max_length=256)
    item = ds[0]
    assert item["input_ids"].shape == item["labels"].shape
    print("Instruction dataset OK", item["input_ids"].shape)
