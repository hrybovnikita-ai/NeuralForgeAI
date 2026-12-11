"""NeuralForgeAI's remote OpenAI client, independent of local LLM training."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from openai import APIConnectionError, APIStatusError, AuthenticationError, OpenAI

from ai_engine.openai_engine.config import OpenAIConfig


class NeuralForgeOpenAI:
    def __init__(self) -> None:
        self.client = OpenAI(
            api_key=OpenAIConfig.api_key(),
            base_url="https://api.openai.com/v1",
            timeout=30.0,
            max_retries=2,
        )

    def list_models(self) -> list[str]:
        return sorted(model.id for model in self.client.models.list())

    @staticmethod
    def _usage(response: Any) -> dict[str, int | None]:
        metadata = getattr(response, "usage", None)
        input_tokens = getattr(metadata, "input_tokens", None)
        output_tokens = getattr(metadata, "output_tokens", None)
        details = getattr(metadata, "output_tokens_details", None)
        thoughts_tokens = getattr(details, "reasoning_tokens", None)
        if output_tokens is not None and thoughts_tokens is not None:
            output_tokens = max(0, output_tokens - thoughts_tokens)
        total_tokens = getattr(metadata, "total_tokens", None)
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens + (thoughts_tokens or 0)
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "thoughts_tokens": thoughts_tokens,
            "total_tokens": total_tokens,
        }

    def generate(
        self, model: str, prompt: str, max_tokens: int = 4096
    ) -> dict[str, Any]:
        response = self.client.responses.create(
            model=model,
            instructions="You are NeuralForge AI, a helpful AI assistant.",
            input=prompt,
            max_output_tokens=max_tokens,
            store=False,
        )
        return {
            "model": response.model,
            "response": response.output_text or "",
            "usage": self._usage(response),
        }

    def stream(
        self, model: str, prompt: str, max_tokens: int = 4096
    ) -> Iterator[dict[str, Any]]:
        usage: dict[str, int | None] = {
            "input_tokens": None,
            "output_tokens": None,
            "thoughts_tokens": None,
            "total_tokens": None,
        }
        events = self.client.responses.create(
            model=model,
            instructions="You are NeuralForge AI, a helpful AI assistant.",
            input=prompt,
            max_output_tokens=max_tokens,
            store=False,
            stream=True,
        )
        for event in events:
            if event.type == "response.output_text.delta":
                yield {"type": "text", "text": event.delta}
            elif event.type == "response.completed":
                usage = self._usage(event.response)
        yield {"type": "usage", "usage": usage}

    def close(self) -> None:
        self.client.close()


def main() -> int:
    engine = None
    try:
        engine = NeuralForgeOpenAI()
        models = engine.list_models()
        print(f"OpenAI connection successful: {len(models)} models available.")
        return 0
    except ValueError:
        print("OpenAI configuration missing: set OPENAI_API_KEY in NeuralForgeAI/.env.")
    except AuthenticationError:
        print("OpenAI authentication failed. Check the locally configured API key.")
    except APIConnectionError:
        print("OpenAI connection failed. Check network access, proxy and TLS configuration.")
    except APIStatusError as error:
        print(f"OpenAI request failed (HTTP {error.status_code}).")
    finally:
        if engine is not None:
            engine.close()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
