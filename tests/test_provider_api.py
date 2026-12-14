from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_engine import provider_gateway as gateway_module
from ai_engine.nlp.chat_generate import NeuralForgeChat
from ai_engine.nlp.chat_template import ChatTemplate
from ai_engine.provider_gateway import (
    LocalProvider,
    ProviderConfigurationError,
    ProviderGateway,
    ProviderRequestError,
    UsageTracker,
)
from backend.ai_api import router as ai_router


class FakeUsage:
    def snapshot(self) -> dict[str, dict[str, int]]:
        return {
            "gemini": {
                "requests": 1,
                "input_tokens": 3,
                "output_tokens": 2,
                "thoughts_tokens": 0,
                "total_tokens": 5,
            }
        }


class FakeProviderGateway:
    def __init__(self) -> None:
        self.usage = FakeUsage()
        self.error: Exception | None = None
        self.last_max_tokens: int | None = None

    def providers(self) -> list[dict[str, Any]]:
        return [
            {"id": "gemini", "configured": True},
            {"id": "openai", "configured": False},
            {"id": "local", "configured": True},
        ]

    def list_models(self, provider: str) -> list[str]:
        if self.error:
            raise self.error
        return [f"{provider}-model"]

    def generate(
        self, provider: str, model: str, prompt: str, max_tokens: int
    ) -> dict[str, Any]:
        self.last_max_tokens = max_tokens
        if self.error:
            raise self.error
        return {
            "provider": provider,
            "model": model,
            "response": f"answer to {prompt}",
            "usage": {
                "input_tokens": 3,
                "output_tokens": 2,
                "thoughts_tokens": 0,
                "total_tokens": 5,
            },
        }

    def stream(
        self, provider: str, model: str, prompt: str, max_tokens: int
    ):
        self.last_max_tokens = max_tokens
        if self.error:
            raise self.error
        yield {"provider": provider, "type": "text", "text": "chunk"}
        yield {
            "provider": provider,
            "type": "usage",
            "usage": {
                "input_tokens": 3,
                "output_tokens": 2,
                "thoughts_tokens": 0,
                "total_tokens": 5,
            },
        }


@pytest.fixture
def provider_gateway() -> FakeProviderGateway:
    return FakeProviderGateway()


@pytest.fixture
def client(provider_gateway: FakeProviderGateway) -> TestClient:
    app = FastAPI()
    app.state.provider_gateway = provider_gateway
    app.include_router(ai_router)
    return TestClient(app)


def test_provider_discovery_and_switching(
    client: TestClient, provider_gateway: FakeProviderGateway
) -> None:
    assert client.get("/api/ai/providers").json() == provider_gateway.providers()
    assert client.get("/api/ai/providers/openai/models").json() == ["openai-model"]

    response = client.post(
        "/api/ai/generate",
        json={
            "provider": "local",
            "model": "local-model",
            "prompt": "hello",
            "max_tokens": 16,
        },
    )

    assert response.status_code == 200
    assert response.json()["provider"] == "local"
    assert response.json()["usage"]["total_tokens"] == 5


def test_stream_and_usage_endpoints(
    client: TestClient, provider_gateway: FakeProviderGateway
) -> None:
    streamed = client.post(
        "/api/ai/stream",
        json={"provider": "gemini", "model": "gemini-model", "prompt": "hello"},
    )
    usage = client.get("/api/ai/usage")

    assert streamed.status_code == 200
    assert "text/event-stream" in streamed.headers["content-type"]
    assert '"text": "chunk"' in streamed.text
    assert "event: done" in streamed.text
    assert provider_gateway.last_max_tokens == 4096
    assert usage.json()["gemini"]["total_tokens"] == 5


def test_provider_errors_are_sanitized_and_invalid_provider_rejected(
    client: TestClient, provider_gateway: FakeProviderGateway
) -> None:
    provider_gateway.error = ProviderRequestError("Gemini request failed (HTTP 429).")
    failure = client.get("/api/ai/providers/gemini/models")
    invalid = client.post(
        "/api/ai/generate",
        json={"provider": "unknown", "model": "model", "prompt": "hello"},
    )

    assert failure.status_code == 502
    assert "429" in failure.json()["detail"]
    assert invalid.status_code == 422


def test_missing_provider_configuration_returns_service_unavailable(
    client: TestClient, provider_gateway: FakeProviderGateway
) -> None:
    provider_gateway.error = ProviderConfigurationError(
        "The gemini provider is not configured."
    )
    response = client.post(
        "/api/ai/generate",
        json={"provider": "gemini", "model": "gemini-model", "prompt": "hello"},
    )

    assert response.status_code == 503
    assert "not configured" in response.json()["detail"]


def test_gateway_sanitizes_provider_failures_and_tracks_usage(monkeypatch) -> None:
    engine = Mock()
    engine.list_models.side_effect = gateway_module.gemini_errors.APIError(
        403, {"error": {"message": "secret provider detail"}}
    )
    monkeypatch.setattr(gateway_module, "NeuralForgeGoogle", Mock(return_value=engine))
    gateway = ProviderGateway()

    with pytest.raises(ProviderRequestError, match="HTTP 403") as error:
        gateway.list_models("gemini")

    assert "secret provider detail" not in str(error.value)
    engine.close.assert_called_once()

    usage = UsageTracker()
    usage.record(
        "gemini",
        {
            "input_tokens": 2,
            "output_tokens": 1,
            "thoughts_tokens": 1,
            "total_tokens": 4,
        },
    )
    usage.record(
        "gemini",
        {
            "input_tokens": 4,
            "output_tokens": 2,
            "thoughts_tokens": 2,
            "total_tokens": 8,
        },
    )
    assert usage.snapshot()["gemini"] == {
        "requests": 2,
        "input_tokens": 6,
        "output_tokens": 3,
        "thoughts_tokens": 3,
        "total_tokens": 12,
    }


def test_local_provider_discovers_and_streams_without_loading_training(
    tmp_path, monkeypatch
) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "llm_v2_tokenizer.json").write_text("{}", encoding="utf-8")
    import zipfile

    with zipfile.ZipFile(models_dir / "llm_v2_sft_model.pt", "w") as archive:
        archive.writestr("mock/data.pkl", b"mock")
        archive.writestr("mock/data/0", b"mock")

    class FakeChat:
        checkpoint_path = models_dir / "llm_v2_sft_model.pt"
        tokenizer = SimpleNamespace(encode=lambda text: text.split())

        def stream(self, prompt: str, max_new_tokens: int):
            assert prompt == "Hello"
            assert max_new_tokens == 8
            yield "Hel"
            yield "Hello"
            yield "Hi there"

    monkeypatch.setattr(gateway_module, "NeuralForgeChat", Mock(return_value=FakeChat()))
    local = LocalProvider(models_dir)

    assert "llm_v2_sft_model" in local.list_models()
    assert list(local.stream("llm_v2_sft_model", "Hello", 8)) == [
        {"type": "text", "text": "Hel"},
        {"type": "text", "text": "lo"},
        {"type": "snapshot", "text": "Hi there"},
        {
            "type": "usage",
            "usage": {
                "input_tokens": 1 + len(
                    FakeChat.tokenizer.encode(ChatTemplate.format_prompt("Hello"))
                ),
                "output_tokens": 2,
                "thoughts_tokens": 0,
                "total_tokens": 1
                + len(FakeChat.tokenizer.encode(ChatTemplate.format_prompt("Hello")))
                + 2,
            },
        },
    ]


def test_local_chat_stream_yields_incremental_text() -> None:
    class FakeTokenizer:
        bos_id = 1
        eos_id = 9
        tokenizer = SimpleNamespace(token_to_id=lambda token: None)

        @staticmethod
        def encode(text: str) -> list[int]:
            return [2]

        @staticmethod
        def decode(tokens: list[int]) -> str:
            return "x" * len(tokens)

    class FakeModel:
        def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
            logits = torch.zeros((1, tokens.shape[1], 10))
            logits[:, :, 5] = 10
            return logits

    chat = cast(Any, NeuralForgeChat.__new__(NeuralForgeChat))
    chat.tokenizer = FakeTokenizer()
    chat.model = FakeModel()
    chat.device = torch.device("cpu")
    chat.context_length = 8

    assert list(
        chat.stream("hello", max_new_tokens=3, top_k=0, top_p=1.0)
    ) == ["x", "xx", "xxx"]
    assert chat.generate(
        "hello", max_new_tokens=3, top_k=0, top_p=1.0
    ) == "xxx"
