"""Offline tests: no credentials or live requests are needed."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ai_engine.openai_engine import client, config


def test_config_is_project_relative_and_does_not_mutate_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=offline-test-key\n", encoding="utf-8")
    monkeypatch.setattr(config, "ENV_PATH", env)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path.parent)
    assert config.OpenAIConfig.api_key() == "offline-test-key"
    assert "OPENAI_API_KEY" not in config.os.environ
    assert config.ROOT.name == "NeuralForgeAI"


def test_environment_precedence_and_missing_key(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ENV_PATH", tmp_path / "missing.env")
    monkeypatch.setenv("OPENAI_API_KEY", " runtime-test-key ")
    assert config.OpenAIConfig.api_key() == "runtime-test-key"
    monkeypatch.setenv("OPENAI_API_KEY", " ")
    with pytest.raises(ValueError, match="OPENAI_API_KEY is missing"):
        config.OpenAIConfig.validate()
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValueError, match="OPENAI_API_KEY is missing"):
        config.OpenAIConfig.validate()


def test_client_connection_and_cleanup(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    sdk = Mock()
    sdk.models.list.return_value = [SimpleNamespace(id="z"), SimpleNamespace(id="a")]
    constructor = Mock(return_value=sdk)
    monkeypatch.setattr(client, "OpenAI", constructor)
    engine = client.NeuralForgeOpenAI()
    assert engine.list_models() == ["a", "z"]
    assert constructor.call_args.kwargs["base_url"] == "https://api.openai.com/v1"
    assert constructor.call_args.kwargs["timeout"] == 30.0
    assert client.main() == 0
    sdk.close.assert_called_once()
    output = capsys.readouterr().out
    assert "connection successful" in output
    assert "offline-test-key" not in output


def test_generation_streaming_and_usage(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    sdk = Mock()
    sdk.responses.create.return_value = SimpleNamespace(
        model="gpt-test",
        output_text="OpenAI response",
        usage=SimpleNamespace(input_tokens=5, output_tokens=2, total_tokens=7),
    )
    sdk.responses.create.side_effect = [
        SimpleNamespace(
            model="gpt-test",
            output_text="OpenAI response",
            usage=SimpleNamespace(input_tokens=5, output_tokens=2, total_tokens=7),
        ),
        [
            SimpleNamespace(type="response.output_text.delta", delta="OpenAI "),
            SimpleNamespace(type="response.output_text.delta", delta="stream"),
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    usage=SimpleNamespace(
                        input_tokens=5, output_tokens=2, total_tokens=7
                    )
                ),
            ),
        ],
    ]
    monkeypatch.setattr(client, "OpenAI", Mock(return_value=sdk))
    engine = client.NeuralForgeOpenAI()

    result = engine.generate("gpt-test", "Hello")
    streamed = list(engine.stream("gpt-test", "Hello"))

    assert result == {
        "model": "gpt-test",
        "response": "OpenAI response",
        "usage": {
            "input_tokens": 5,
            "output_tokens": 2,
            "thoughts_tokens": None,
            "total_tokens": 7,
        },
    }
    assert streamed == [
        {"type": "text", "text": "OpenAI "},
        {"type": "text", "text": "stream"},
        {
            "type": "usage",
            "usage": {
                "input_tokens": 5,
                "output_tokens": 2,
                "thoughts_tokens": None,
                "total_tokens": 7,
            },
        },
    ]
    assert sdk.responses.create.call_args.kwargs["stream"] is True
    engine.close()


def test_reasoning_tokens_are_separate_from_visible_output():
    response = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=7,
            output_tokens_details=SimpleNamespace(reasoning_tokens=3),
            total_tokens=17,
        )
    )

    assert client.NeuralForgeOpenAI._usage(response) == {
        "input_tokens": 10,
        "output_tokens": 4,
        "thoughts_tokens": 3,
        "total_tokens": 17,
    }


def test_failure_does_not_claim_success_or_expose_error(monkeypatch, capsys):
    engine = Mock()
    engine.list_models.side_effect = ValueError("sensitive-example-error")
    monkeypatch.setattr(client, "NeuralForgeOpenAI", Mock(return_value=engine))
    assert client.main() == 1
    engine.close.assert_called_once()
    output = capsys.readouterr().out
    assert "successful" not in output
    assert "sensitive-example-error" not in output
