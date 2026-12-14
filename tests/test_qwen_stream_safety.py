from queue import Queue
import sys
from types import SimpleNamespace

import pytest
import torch

from ai_engine.qwen_lora.chat_generate import QwenChat


class Streamer:
    def __init__(self, *args, timeout, **kwargs):
        self.queue = Queue()
        self.timeout = timeout

    def __next__(self):
        item = self.queue.get(timeout=self.timeout)
        if item is None:
            raise StopIteration
        return item

    def on_finalized_text(self, text, stream_end=False):
        if text:
            self.queue.put(text)
        if stream_end:
            self.queue.put(None)


def chat(monkeypatch, generate):
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        TextIteratorStreamer=Streamer, StoppingCriteria=object, StoppingCriteriaList=list))
    instance = QwenChat.__new__(QwenChat)
    instance.model = SimpleNamespace(generate=generate)
    instance.tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=0)
    instance._prompt_ids = lambda *args, **kwargs: torch.tensor([[1]])
    return instance


def test_worker_failure_propagates_without_hanging(monkeypatch):
    def fail(**kwargs):
        assert torch.is_inference_mode_enabled()
        raise ValueError("mock failure")
    with pytest.raises(RuntimeError, match="Qwen generation failed"):
        list(chat(monkeypatch, fail).stream("hello"))


def test_worker_success_preserves_snapshots(monkeypatch):
    def generate(**kwargs):
        kwargs["streamer"].on_finalized_text("hello")
        kwargs["streamer"].on_finalized_text(" world", stream_end=True)
    assert list(chat(monkeypatch, generate).stream("hello")) == ["hello", "hello world"]
