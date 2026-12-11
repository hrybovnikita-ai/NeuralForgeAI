from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ai_engine.google_engine import client, config


def test_project_config_and_environment_precedence(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("GOOGLE_API_KEY=offline-test-key\n", encoding="utf-8")
    monkeypatch.setattr(config, "ENV_PATH", path)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path.parent)
    assert config.GoogleConfig.api_key() == "offline-test-key"
    assert "GOOGLE_API_KEY" not in config.os.environ
    monkeypatch.setenv("GOOGLE_API_KEY", "runtime-test-key")
    assert config.GoogleConfig.api_key() == "runtime-test-key"
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        config.GoogleConfig.api_key()


def test_connection_and_cleanup(monkeypatch, capsys):
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-test-key")
    sdk = Mock()
    sdk.models.list.return_value = [
        SimpleNamespace(name="models/z", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/a", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/embedding", supported_actions=["embedContent"]),
    ]
    constructor = Mock(return_value=sdk)
    monkeypatch.setattr(client.genai, "Client", constructor)
    engine = client.NeuralForgeGoogle()
    assert engine.list_models() == ["models/a", "models/z"]
    assert constructor.call_args.kwargs["http_options"].base_url == "https://generativelanguage.googleapis.com"
    assert client.main() == 0
    sdk.close.assert_called_once()
    output = capsys.readouterr().out
    assert "connection successful" in output
    assert "offline-test-key" not in output


def test_generation_streaming_and_usage(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-test-key")
    sdk = Mock()
    sdk.models.generate_content.return_value = SimpleNamespace(
        text="Gemini response",
        model_version="models/gemini-test",
        usage_metadata=SimpleNamespace(
            prompt_token_count=4,
            candidates_token_count=3,
            thoughts_token_count=2,
            total_token_count=9,
        ),
        candidates=[
            SimpleNamespace(finish_reason=client.types.FinishReason.MAX_TOKENS)
        ],
    )
    sdk.models.generate_content_stream.return_value = [
        SimpleNamespace(text="Gemini ", usage_metadata=None),
        SimpleNamespace(
            text="stream",
            usage_metadata=SimpleNamespace(
                prompt_token_count=4,
                candidates_token_count=2,
                thoughts_token_count=3,
                total_token_count=9,
            ),
            candidates=[
                SimpleNamespace(finish_reason=client.types.FinishReason.MAX_TOKENS)
            ],
        ),
    ]
    monkeypatch.setattr(client.genai, "Client", Mock(return_value=sdk))
    engine = client.NeuralForgeGoogle()

    result = engine.generate("models/gemini-test", "Hello")
    streamed = list(engine.stream("models/gemini-test", "Hello"))

    assert result == {
        "model": "models/gemini-test",
        "response": "Gemini response",
        "usage": {
            "input_tokens": 4,
            "output_tokens": 3,
            "thoughts_tokens": 2,
            "total_tokens": 9,
        },
        "finish_reason": "MAX_TOKENS",
        "truncated": True,
    }
    assert streamed == [
        {"type": "text", "text": "Gemini "},
        {"type": "text", "text": "stream"},
        {
            "type": "usage",
            "usage": {
                "input_tokens": 4,
                "output_tokens": 2,
                "thoughts_tokens": 3,
                "total_tokens": 9,
            },
            "finish_reason": "MAX_TOKENS",
            "truncated": True,
        },
    ]
    for call in (
        sdk.models.generate_content.call_args,
        sdk.models.generate_content_stream.call_args,
    ):
        assert call.kwargs["config"].max_output_tokens == 4096
        assert call.kwargs["config"].automatic_continuation is True
    assert sdk.models.generate_content.call_args.kwargs["contents"] == "Hello"
    engine.close()


def test_errors_are_sanitized(monkeypatch, capsys):
    engine = Mock()
    engine.list_models.side_effect = client.errors.APIError(403, {"error": {"message": "sensitive-value"}})
    monkeypatch.setattr(client, "NeuralForgeGoogle", Mock(return_value=engine))
    assert client.main() == 1
    output = capsys.readouterr().out
    assert "403" in output
    assert "sensitive-value" not in output
    engine.close.assert_called_once()
