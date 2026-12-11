import json
from pathlib import Path

import pytest
import torch

from ai_engine.nlp import sft_training as sft
from ai_engine.nlp.bpe_tokenizer import NeuralForgeBPETokenizer
from ai_engine.nlp.chat_generate import NeuralForgeChat
from ai_engine.nlp.chat_evaluate import evaluate as chat_evaluate
from ai_engine.nlp.instruction_dataset import InstructionDataset, IGNORE_INDEX
from ai_engine.nlp.chat_template import ChatTemplate
from ai_engine.nlp.llm_v2 import NeuralForgeLLMV2


@pytest.fixture
def setup_run(tmp_path):
    tokenizer = NeuralForgeBPETokenizer()
    tokenizer.load(sft.TOKENIZER_PATH)
    config = dict(vocab_size=tokenizer.vocab_size, d_model=16, num_heads=2,
                  num_layers=1, max_seq_len=256, dropout=0.1)
    torch.manual_seed(7)
    base = tmp_path / "base.pt"
    torch.save({"config": config, "step": 0,
                "model_state_dict": NeuralForgeLLMV2(**config).state_dict(),
                "fingerprints": {sft.TOKENIZER_PATH.name: sft.fingerprint(sft.TOKENIZER_PATH)}}, base)
    data = tmp_path / "data"
    data.mkdir()
    for split in ("train", "validation", "test"):
        samples = [{"instruction": f"Say {i}", "response": "Hello " * (i + 1)} for i in range(5)]
        (data / f"{split}.jsonl").write_text("\n".join(json.dumps(s) for s in samples), encoding="utf-8")

    def args(name, *extra):
        return sft.build_parser().parse_args([
            "--base-checkpoint", str(base), "--dataset-dir", str(data),
            "--output-dir", str(tmp_path), "--log-dir", str(tmp_path / "logs" / name),
            "--checkpoint-name", name, "--epochs", "2", "--batch-size", "2",
            "--gradient-accumulation-steps", "2", "--warmup-steps", "1",
            "--cpu-threads", "1", "--device", "cpu", *extra])
    return args, tokenizer, data


def test_resume_matches_uninterrupted_and_saves_state(setup_run, tmp_path):
    args, _, _ = setup_run
    report = sft.train(args("whole"))
    assert report["split"] == "test" and report["samples"] == 5
    sft.train(args("paused", "--stop-after-epochs", "1"))
    last = tmp_path / "paused_last.pt"
    sft.train(args("paused", "--resume", str(last)))
    actual = torch.load(last, weights_only=True)
    expected = torch.load(tmp_path / "whole_last.pt", weights_only=True)
    assert actual["step"] == 4  # Includes the partial accumulation window.
    for key, value in expected["model_state_dict"].items():
        torch.testing.assert_close(actual["model_state_dict"][key], value, rtol=0, atol=0)
    for key in ("optimizer_state_dict", "scheduler_state_dict", "rng_states", "dataset_fingerprints"):
        assert key in actual
    assert actual["scheduler_state_dict"] == expected["scheduler_state_dict"]
    assert (tmp_path / "paused_best.pt").exists()
    assert list((tmp_path / "logs").rglob("events.out.tfevents.*"))


def test_resume_rejects_changed_data_and_settings(setup_run, tmp_path):
    args, _, data = setup_run
    sft.train(args("run", "--stop-after-epochs", "1"))
    last = str(tmp_path / "run_last.pt")
    with pytest.raises(ValueError, match="settings mismatch"):
        sft.train(args("run", "--resume", last, "--lr", "0.001"))
    with (data / "test.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        sft.train(args("run", "--resume", last))
    with pytest.raises(FileExistsError):
        sft.train(args("run"))


def test_mask_alignment_and_custom_chat(setup_run, tmp_path):
    args, tokenizer, data = setup_run
    dataset = InstructionDataset(data / "train.jsonl", tokenizer, 256)
    sample = dataset[0]
    prompt = [tokenizer.bos_id] + tokenizer.encode(ChatTemplate.format_prompt("Say 0"))
    response = tokenizer.encode(" Hello ") + [tokenizer.eos_id]
    assert sample["labels"].shape == (256,)
    assert (sample["labels"][:len(prompt) - 1] == IGNORE_INDEX).all()
    assert sample["labels"][sample["labels"] != IGNORE_INDEX].tolist() == response
    sft.train(args("chat", "--epochs", "1"))
    chat = NeuralForgeChat(checkpoint=tmp_path / "chat_best.pt")
    assert isinstance(chat.generate("Hello", max_new_tokens=2), str)
    corrupt = torch.load(tmp_path / "chat_best.pt", weights_only=True)
    corrupt["fingerprints"][sft.TOKENIZER_PATH.name] = "bad"
    torch.save(corrupt, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="Tokenizer"):
        NeuralForgeChat(checkpoint=tmp_path / "bad.pt")


def test_early_stopping_keeps_best_separate(setup_run, tmp_path, monkeypatch):
    args, _, _ = setup_run
    losses = iter([1.0, 2.0, 3.0])
    monkeypatch.setattr(sft, "evaluate", lambda *a: next(losses))
    sft.train(args("early", "--epochs", "5", "--patience", "1"))
    assert torch.load(tmp_path / "early_best.pt", weights_only=True)["epoch"] == 1
    assert torch.load(tmp_path / "early_last.pt", weights_only=True)["epoch"] == 2


def test_custom_checkpoint_test_evaluation(setup_run, tmp_path):
    args, _, data = setup_run
    trained = sft.train(args("evaluation", "--epochs", "1"))
    output = tmp_path / "evaluation.json"
    evaluated = chat_evaluate(checkpoint=tmp_path / "evaluation_best.pt", dataset_dir=data, output=output)
    assert evaluated["split"] == "test"
    assert evaluated["loss"] == pytest.approx(trained["loss"])
    with pytest.raises(FileExistsError):
        chat_evaluate(checkpoint=tmp_path / "evaluation_best.pt", dataset_dir=data, output=output)


def test_accumulation_matches_response_token_weighted_large_batch(setup_run, tmp_path):
    args, _, _ = setup_run
    base = tmp_path / "base.pt"
    checkpoint = torch.load(base, weights_only=True)
    checkpoint["config"]["dropout"] = 0.0
    torch.save(checkpoint, base)
    sft.train(args("micro", "--epochs", "1"))
    sft.train(args("large", "--epochs", "1", "--batch-size", "4", "--gradient-accumulation-steps", "1"))
    micro = torch.load(tmp_path / "micro_last.pt", weights_only=True)
    large = torch.load(tmp_path / "large_last.pt", weights_only=True)
    for key, value in micro["model_state_dict"].items():
        torch.testing.assert_close(value, large["model_state_dict"][key], atol=2e-7, rtol=1e-5)
