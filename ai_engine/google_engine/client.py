"""Run with python -m ai_engine.google_engine.client to verify connectivity."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from google import genai
from google.genai import errors, types
import httpx2

from ai_engine.google_engine.config import GoogleConfig


class NeuralForgeGoogle:
    def __init__(self) -> None:
        self.client = genai.Client(
            api_key=GoogleConfig.api_key(),
            enterprise=False,
            http_options=types.HttpOptions(
                base_url="https://generativelanguage.googleapis.com",
                api_version="v1beta",
                timeout=30000,
            ),
        )

    def list_models(self) -> list[str]:
        return sorted(
            model.name
            for model in self.client.models.list()
            if model.name and self._supports_generation(model)
        )

    @staticmethod
    def _supports_generation(model: Any) -> bool:
        actions = getattr(model, "supported_actions", None)
        return not actions or "generateContent" in actions

    @staticmethod
    def _usage(response: Any) -> dict[str, int | None]:
        metadata = getattr(response, "usage_metadata", None)
        input_tokens = getattr(metadata, "prompt_token_count", None)
        output_tokens = getattr(metadata, "candidates_token_count", None)
        thoughts_tokens = getattr(metadata, "thoughts_token_count", None)
        total_tokens = getattr(metadata, "total_token_count", None)
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens + (thoughts_tokens or 0)
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "thoughts_tokens": thoughts_tokens,
            "total_tokens": total_tokens,
        }

    @staticmethod
    def _finish_reason(response: Any) -> str | None:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return None
        reason = getattr(candidates[0], "finish_reason", None)
        if reason is None:
            return None
        return getattr(reason, "name", None) or str(reason).rsplit(".", 1)[-1]

    @staticmethod
    def _is_truncated(finish_reason: str | None) -> bool:
        return finish_reason in {"MAX_TOKENS", "CONTINUATION"}

    def generate(
        self, model: str, prompt: str, max_tokens: int = 4096
    ) -> dict[str, Any]:
        response = self.client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=max_tokens,
                automatic_continuation=True,
            ),
        )
        finish_reason = self._finish_reason(response)
        return {
            "model": getattr(response, "model_version", None) or model,
            "response": response.text or "",
            "usage": self._usage(response),
            "finish_reason": finish_reason,
            "truncated": self._is_truncated(finish_reason),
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
        finish_reason = None
        for response in self.client.models.generate_content_stream(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=max_tokens,
                automatic_continuation=True,
            ),
        ):
            if response.text:
                yield {"type": "text", "text": response.text}
            if getattr(response, "usage_metadata", None) is not None:
                usage = self._usage(response)
            response_finish_reason = self._finish_reason(response)
            if response_finish_reason is not None:
                finish_reason = response_finish_reason
        yield {
            "type": "usage",
            "usage": usage,
            "finish_reason": finish_reason,
            "truncated": self._is_truncated(finish_reason),
        }

    def close(self) -> None:
        self.client.close()


def main() -> int:
    engine = None
    try:
        engine = NeuralForgeGoogle()
        models = engine.list_models()
        print(f"Google Gemini connection successful: {len(models)} models available.")
        return 0
    except ValueError:
        print("Google configuration invalid: check GOOGLE_API_KEY in NeuralForgeAI/.env.")
    except errors.APIError as error:
        print(f"Google Gemini request failed (HTTP {error.code}). Check key validity and API permissions.")
    except httpx2.HTTPError:
        print("Google Gemini connection failed. Check network access, proxy and TLS configuration.")
    finally:
        if engine is not None:
            engine.close()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
