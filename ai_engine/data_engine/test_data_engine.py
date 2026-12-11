import json

import pytest

from ai_engine.data_engine.data_cleaner import DataCleaner
from ai_engine.data_engine.data_pipeline import DataPipeline
from ai_engine.data_engine.data_validator import DataValidator
from ai_engine.nlp.instruction_dataset import InstructionDataset


def test_cleaning_normalizes_and_deduplicates():
    samples = [{"instruction": " Hello\x00 ", "response": " Yes\r\n "},
               {"instruction": "hello", "response": "duplicate"},
               {"instruction": "", "response": "bad"}, None]
    cleaned, stats = DataCleaner().clean(samples)
    assert cleaned == [{"instruction": "Hello", "response": "Yes"}]
    assert stats == {"total": 4, "accepted": 1, "duplicates": 1, "invalid": 2}


def test_splits_are_disjoint_deterministic_and_preserved(tmp_path):
    samples = [{"instruction": str(i), "response": "yes"} for i in range(100)]
    original = list(samples)
    pipeline = DataPipeline(seed=42)
    splits = pipeline.split(samples)
    assert samples == original
    assert splits == pipeline.split(samples)
    assert [len(splits[s]) for s in ("train", "validation", "test")] == [80, 10, 10]
    assert len({s["instruction"] for split in splits.values() for s in split}) == 100
    output = tmp_path / "splits"
    pipeline.save(splits, output)
    before = (output / "train.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        pipeline.save(splits, output)
    assert (output / "train.jsonl").read_bytes() == before
    with pytest.raises(ValueError):
        pipeline.split(samples[:2])


def test_validation_agrees_with_sft_encoding(tmp_path):
    validator = DataValidator(max_length=256)
    accepted, stats = validator.validate([
        {"instruction": "Hello", "response": "World"},
        {"instruction": "Hello " * 1000, "response": "World"},
        {"instruction": "", "response": "World"},
    ])
    assert stats["accepted"] == stats["invalid"] == stats["too_long"] == 1
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(accepted[0]), encoding="utf-8")
    assert InstructionDataset(path, validator.tokenizer, 256)[0]["input_ids"].shape == (256,)
