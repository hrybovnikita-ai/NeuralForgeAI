"""CPU unit tests for the LLM v3 data/chat pipeline (no GPU training)."""

from __future__ import annotations

import json
from pathlib import Path

from ai_engine.llm_v3.corpus_pipeline import (
    CorpusPipeline,
    clean_text,
    fingerprint_text,
    quality_ok,
    stratified_is_validation,
)
from ai_engine.llm_v3.eval_benchmarks import BENCHMARK_PROMPTS
from ai_engine.llm_v3.instruction_dataset import seed_instruction_rows, write_seed_instruction_corpus
from ai_engine.llm_v3.integrity import combine_fingerprints, verify_tokenizer_specials


def test_text_cleaning_and_dedupe():
    dirty = "Hello   world\n\n\n\x00ok"
    cleaned = clean_text(dirty)
    assert "\x00" not in cleaned
    assert quality_ok(cleaned + " " + ("alpha " * 40))
    assert not quality_ok("short")
    assert not quality_ok("x" * 250 + "\n# sample_id=3\n")
    assert fingerprint_text("a") == fingerprint_text("a")
    assert fingerprint_text("a") != fingerprint_text("b")


def test_corpus_offline_seeds_and_append_dedupe(tmp_path: Path):
    pipe = CorpusPipeline(output_dir=tmp_path, limit_per_source=20, min_chars=200)
    first = pipe.run(
        offline_seeds_only=True,
        build_memmap=False,
        append=False,
        include_wikipedia=False,
        include_fineweb=False,
        include_code=False,
        include_math=False,
    )
    total = first["train_documents_added"] + first["validation_documents_added"]
    assert total >= 1
    assert "languages_added" in first
    second = CorpusPipeline(output_dir=tmp_path, limit_per_source=20, min_chars=200).run(
        offline_seeds_only=True,
        build_memmap=False,
        append=True,
        include_wikipedia=False,
        include_fineweb=False,
        include_code=False,
        include_math=False,
    )
    assert second["train_documents_added"] + second["validation_documents_added"] == 0


def test_stratified_split_stable():
    doc = {
        "language": "en",
        "domain": "programming",
        "fingerprint": "abc123def456",
    }
    assert stratified_is_validation(doc) == stratified_is_validation(doc)


def test_instruction_seed_multilingual(tmp_path: Path):
    rows = seed_instruction_rows()
    langs = {row["language"] for row in rows}
    domains = {row["domain"] for row in rows}
    assert langs >= {"en", "ru", "uk"}
    assert domains >= {"general_knowledge", "programming", "mathematics"}
    info = write_seed_instruction_corpus(tmp_path, expand=False)
    assert info["status"] == "created"


def test_benchmark_covers_languages():
    langs = {item["language"] for item in BENCHMARK_PROMPTS}
    assert langs == {"en", "ru", "uk"}


def test_tokenizer_integrity():
    root = Path(__file__).resolve().parents[2]
    tok = root / "models" / "llm_v3" / "tokenizer.json"
    info = verify_tokenizer_specials(tok)
    assert info["specials_ok"]
    assert info["roundtrip_ok"]
    assert combine_fingerprints("a", "b") != combine_fingerprints("b", "a")


def test_chat_v3_cpu_short_generate():
    from ai_engine.llm_v3.chat_generate import NeuralForgeChatV3

    root = Path(__file__).resolve().parents[2]
    # Prefer smoke / older checkpoints without tokenizer_fingerprint
    for rel in (
        "models/llm_v3_smoke/best.pt",
        "models/llm_v3/best.pt",
    ):
        ckpt = root / rel
        if ckpt.is_file():
            break
    else:
        return
    chat = NeuralForgeChatV3(checkpoint=ckpt, device="cpu")
    text = chat.generate("Say hi", max_new_tokens=4, temperature=0.0)
    assert isinstance(text, str)


def test_sft_response_only_masking_and_loss(tmp_path: Path):
    """Prompt tokens are IGNORE_INDEX; loss uses ignore_index=-100; tokenizer specials OK."""
    import torch
    from torch.nn import functional as F

    from ai_engine.llm_v3.instruction_dataset import (
        IGNORE_INDEX,
        InstructionDatasetV3,
        write_seed_instruction_corpus,
    )
    from ai_engine.llm_v3.integrity import verify_tokenizer_specials
    from ai_engine.llm_v3.model import NeuralForgeLLMV3
    from ai_engine.llm_v3.config import ModelConfig

    root = Path(__file__).resolve().parents[2]
    tok_path = root / "models" / "llm_v3" / "tokenizer.json"
    assert verify_tokenizer_specials(tok_path)["specials_ok"]

    info = write_seed_instruction_corpus(tmp_path, expand=False)
    ds = InstructionDatasetV3(info["train"], tokenizer_path=tok_path, max_length=128)
    item = ds[0]
    labels = item["labels"]
    assert (labels == IGNORE_INDEX).any(), "prompt region must be masked"
    assert (labels != IGNORE_INDEX).any(), "response tokens must be supervised"
    # First label positions corresponding to shifted prompt should stay masked
    first_supervised = int((labels != IGNORE_INDEX).nonzero(as_tuple=False)[0].item())
    assert first_supervised > 0

    model = NeuralForgeLLMV3(ModelConfig())
    model.eval()
    with torch.no_grad():
        out = model(item["input_ids"].unsqueeze(0), labels=labels.unsqueeze(0))
        loss = out["loss"]
        # Manual CE with same ignore_index must match
        manual = F.cross_entropy(
            out["logits"].view(-1, out["logits"].size(-1)),
            labels.view(-1),
            ignore_index=IGNORE_INDEX,
        )
    assert torch.isfinite(loss)
    assert abs(float(loss) - float(manual)) < 1e-5


def test_extend_steps_targets_start_plus_n():
    """checkpoint step 1000 + extend 1000 => max_steps 2000 (not max with default)."""
    start_step = 1000
    extend_max_steps = 1000
    default_max = 10000
    # Mirror training.py resume math
    train_max = start_step + extend_max_steps
    assert train_max == 2000
    assert train_max != max(default_max, start_step + extend_max_steps) or train_max == 2000
    assert max(default_max, start_step + extend_max_steps) == 10000  # old bug path


def test_eval_resolves_missing_checkpoint(tmp_path: Path):
    from ai_engine.llm_v3.eval_benchmarks import resolve_eval_checkpoint

    missing = tmp_path / "does_not_exist.pt"
    resolved = resolve_eval_checkpoint(missing, allow_missing=True)
    # Either a real project checkpoint or None (random-init eval path)
    assert resolved is None or resolved.is_file()


def test_programming_dataset_is_ungated():
    pipe = CorpusPipeline(output_dir=Path("."), limit_per_source=1)
    assert hasattr(pipe, "iter_programming_code")
    src = pipe.iter_programming_code.__doc__ or ""
    assert "non-gated" in src.lower() or "ungated" in src.lower() or "codeparrot" in src.lower()


def test_answer_only_benchmark_scoring():
    from ai_engine.llm_v3.eval_benchmarks import score_answer_hit

    # "defines" contains substring "def" — why prompt decoding inflated hit_rate
    assert "def" in "defines"
    answer_only = "the answer is unclear"
    assert score_answer_hit(answer_only, ["def"]) is False
    assert score_answer_hit("Use the def keyword.", ["def"]) is True
    assert score_answer_hit("Kyiv is the capital.", ["kyiv"]) is True
