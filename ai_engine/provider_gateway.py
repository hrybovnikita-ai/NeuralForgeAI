from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx2
from google.genai import errors as gemini_errors
from openai import APIConnectionError, APIError as OpenAIAPIError

from ai_engine.google_engine.client import NeuralForgeGoogle
from ai_engine.google_engine.config import GoogleConfig
from ai_engine.nlp.chat_generate import NeuralForgeChat
from ai_engine.nlp.chat_template import ChatTemplate
from ai_engine.openai_engine.client import NeuralForgeOpenAI
from ai_engine.openai_engine.config import OpenAIConfig

logger = logging.getLogger(__name__)

ProviderName = Literal["gemini", "openai", "local"]


class ProviderConfigurationError(Exception):
    pass


class ProviderRequestError(Exception):
    pass


class Provider(Protocol):
    def list_models(self) -> list[str]: ...

    def generate(
        self, model: str, prompt: str, max_tokens: int
    ) -> dict[str, Any]: ...

    def stream(
        self, model: str, prompt: str, max_tokens: int
    ) -> Iterator[dict[str, Any]]: ...

    def close(self) -> None: ...


class UsageTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._totals: dict[str, dict[str, int]] = {}

    def record(self, provider: str, usage: dict[str, int | None]) -> None:
        with self._lock:
            totals = self._totals.setdefault(
                provider,
                {
                    "requests": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "thoughts_tokens": 0,
                    "total_tokens": 0,
                },
            )
            totals["requests"] += 1
            for key in (
                "input_tokens",
                "output_tokens",
                "thoughts_tokens",
                "total_tokens",
            ):
                totals[key] += usage.get(key) or 0

    def snapshot(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {provider: totals.copy() for provider, totals in self._totals.items()}


class LocalProvider:
    """Discovers local llm_v2 / llm_v3 / Qwen checkpoints without paid APIs."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self._chat: Any | None = None
        self._chat_key: str | None = None

    def list_models(self) -> list[str]:
        models: list[str] = []
        tokenizer_path = self.models_dir / "llm_v2_tokenizer.json"
        if tokenizer_path.is_file():
            models.extend(
                sorted(
                    path.stem
                    for path in self.models_dir.glob("llm_v2_sft*.pt")
                    if path.is_file()
                )
            )

        v3_best = self.models_dir / "llm_v3" / "best.pt"
        v3_tok = self.models_dir / "llm_v3" / "tokenizer.json"
        if v3_best.is_file() and v3_tok.is_file():
            models.append("llm_v3")
        for sft_dir in sorted(self.models_dir.glob("llm_v3_sft*")):
            if (sft_dir / "best.pt").is_file() and v3_tok.is_file():
                models.append(sft_dir.name)

        qwen_adapter = self.models_dir / "qwen25_1_5b_lora"
        qwen_smoke = self.models_dir / "qwen25_1_5b_lora_smoke"
        if (qwen_adapter / "adapter_config.json").is_file() or (
            qwen_adapter / "train_summary.json"
        ).is_file():
            models.append("qwen2.5-1.5b-lora")
        if (qwen_smoke / "adapter_config.json").is_file() or (
            qwen_smoke / "train_summary.json"
        ).is_file():
            models.append("qwen2.5-1.5b-lora-smoke")
        # Base Instruct is available whenever transformers can resolve it;
        # advertise when an adapter folder exists or HF cache marker is present.
        hf_home = Path.home() / ".cache" / "huggingface" / "hub"
        qwen_cache = any(hf_home.glob("models--Qwen--Qwen2.5-1.5B-Instruct*"))
        if qwen_cache or "qwen2.5-1.5b-lora" in models or "qwen2.5-1.5b-lora-smoke" in models:
            models.append("qwen2.5-1.5b-instruct")

        # De-dupe while preserving order
        seen: set[str] = set()
        ordered: list[str] = []
        for name in models:
            if name not in seen:
                seen.add(name)
                ordered.append(name)
        return ordered

    def _resolve_backend(self, model: str) -> tuple[str, Path | None]:
        available = self.list_models()
        if model not in available:
            raise ValueError(f"Local model '{model}' is not available.")
        if model.startswith("llm_v2"):
            return "v2", self.models_dir / f"{model}.pt"
        if model == "llm_v3":
            return "v3", self.models_dir / "llm_v3" / "best.pt"
        if model.startswith("llm_v3_sft"):
            return "v3", self.models_dir / model / "best.pt"
        if model == "qwen2.5-1.5b-instruct":
            return "qwen", None
        if model == "qwen2.5-1.5b-lora":
            return "qwen", self.models_dir / "qwen25_1_5b_lora"
        if model == "qwen2.5-1.5b-lora-smoke":
            return "qwen", self.models_dir / "qwen25_1_5b_lora_smoke"
        raise ValueError(f"Unknown local model backend for '{model}'.")

    def _get_chat(self, model: str) -> Any:
        backend, path = self._resolve_backend(model)
        key = f"{backend}:{path}"
        if self._chat is not None and self._chat_key == key:
            return self._chat

        if backend == "v2":
            chat: Any = NeuralForgeChat(checkpoint=path)
        elif backend == "v3":
            from ai_engine.llm_v3.chat_generate import NeuralForgeChatV3

            chat = NeuralForgeChatV3(checkpoint=path)  # type: ignore[arg-type]
        else:
            from ai_engine.qwen_lora.chat_generate import QwenChat
            from ai_engine.qwen_lora.config import QwenLoraConfig

            chat = QwenChat(
                model_id=QwenLoraConfig.model_id,
                adapter_path=path,
            )
        self._chat = chat
        self._chat_key = key
        return chat

    @staticmethod
    def _estimate_tokens(chat: Any, prompt: str, response: str) -> tuple[int, int]:
        # Best-effort usage; backends expose different tokenizers.
        try:
            if hasattr(chat, "tokenizer") and hasattr(chat.tokenizer, "encode"):
                encoded_prompt = chat.tokenizer.encode(prompt)
                encoded_resp = chat.tokenizer.encode(response)
                # tokenizers.Tokenizer returns Encoding; HF returns list
                in_ids = getattr(encoded_prompt, "ids", encoded_prompt)
                out_ids = getattr(encoded_resp, "ids", encoded_resp)
                return len(in_ids), len(out_ids)
        except Exception:
            pass
        return max(1, len(prompt.split())), max(1, len(response.split()))

    def _result(self, model: str, prompt: str, response: str, chat: Any) -> dict[str, Any]:
        if model.startswith("llm_v2"):
            formatted_prompt = ChatTemplate.format_prompt(prompt)
            input_tokens = 1 + len(chat.tokenizer.encode(formatted_prompt))
            output_tokens = len(chat.tokenizer.encode(response))
        else:
            input_tokens, output_tokens = self._estimate_tokens(chat, prompt, response)
        return {
            "model": model,
            "response": response,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "thoughts_tokens": 0,
                "total_tokens": input_tokens + output_tokens,
            },
        }

    def generate(
        self, model: str, prompt: str, max_tokens: int
    ) -> dict[str, Any]:
        chat = self._get_chat(model)
        response = chat.generate(prompt, max_new_tokens=max_tokens)
        return self._result(model, prompt, response, chat)

    def stream(
        self, model: str, prompt: str, max_tokens: int
    ) -> Iterator[dict[str, Any]]:
        chat = self._get_chat(model)
        response = ""
        for snapshot in chat.stream(prompt, max_new_tokens=max_tokens):
            if snapshot.startswith(response):
                delta = snapshot[len(response):]
                if delta:
                    yield {"type": "text", "text": delta}
            else:
                yield {"type": "snapshot", "text": snapshot}
            response = snapshot
        yield {"type": "usage", "usage": self._result(model, prompt, response, chat)["usage"]}

    def close(self) -> None:
        return


class ProviderGateway:
    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or Path(__file__).resolve().parents[1] / "models"
        self.usage = UsageTracker()
        self._local_provider = LocalProvider(self.models_dir)

    def providers(self) -> list[dict[str, Any]]:
        return [
            {"id": "gemini", "configured": GoogleConfig.is_configured()},
            {"id": "openai", "configured": OpenAIConfig.is_configured()},
            {"id": "local", "configured": bool(self._local_provider.list_models())},
        ]

    def _create_provider(self, provider: ProviderName) -> Provider:
        try:
            if provider == "gemini":
                return NeuralForgeGoogle()
            if provider == "openai":
                return NeuralForgeOpenAI()
            return self._local_provider
        except ValueError as error:
            raise ProviderConfigurationError(
                f"The {provider} provider is not configured."
            ) from error

    @staticmethod
    def _raise_provider_error(provider: str, error: Exception) -> None:
        if isinstance(error, gemini_errors.APIError):
            logger.warning("%s provider request failed (HTTP %s)", provider, error.code)
            raise ProviderRequestError(
                f"{provider.title()} request failed (HTTP {error.code})."
            ) from error
        if isinstance(error, httpx2.HTTPError):
            logger.warning("%s provider connection failed", provider)
            raise ProviderRequestError(f"{provider.title()} connection failed.") from error
        if isinstance(error, APIConnectionError):
            logger.warning("%s provider connection failed", provider)
            raise ProviderRequestError(f"{provider.title()} connection failed.") from error
        if isinstance(error, OpenAIAPIError):
            status_code = getattr(error, "status_code", None)
            logger.warning("%s provider request failed (HTTP %s)", provider, status_code)
            raise ProviderRequestError(
                f"{provider.title()} request failed (HTTP {status_code})."
            ) from error

    def list_models(self, provider: ProviderName) -> list[str]:
        client = self._create_provider(provider)
        try:
            return client.list_models()
        except (gemini_errors.APIError, httpx2.HTTPError, APIConnectionError, OpenAIAPIError) as error:
            self._raise_provider_error(provider, error)
            raise AssertionError("unreachable")
        finally:
            client.close()

    def generate(
        self, provider: ProviderName, model: str, prompt: str, max_tokens: int
    ) -> dict[str, Any]:
        self._validate_request(prompt, max_tokens)
        client = self._create_provider(provider)
        try:
            result = client.generate(model, prompt, max_tokens)
        except (gemini_errors.APIError, httpx2.HTTPError, APIConnectionError, OpenAIAPIError) as error:
            self._raise_provider_error(provider, error)
            raise AssertionError("unreachable")
        finally:
            client.close()
        if not result["response"].strip():
            raise ProviderRequestError(
                f"{provider.title()} returned no text for this request."
            )
        self.usage.record(provider, result["usage"])
        return {"provider": provider, **result}

    def stream(
        self, provider: ProviderName, model: str, prompt: str, max_tokens: int
    ) -> Iterator[dict[str, Any]]:
        self._validate_request(prompt, max_tokens)
        client = self._create_provider(provider)
        try:
            has_text = False
            try:
                for event in client.stream(model, prompt, max_tokens):
                    if event.get("type") in ("text", "snapshot") and event.get("text"):
                        has_text = True
                    if event.get("type") == "usage":
                        if not has_text:
                            raise ProviderRequestError(
                                f"{provider.title()} returned no text for this request."
                            )
                        self.usage.record(provider, event["usage"])
                    yield {"provider": provider, "model": model, **event}
            except (
                gemini_errors.APIError,
                httpx2.HTTPError,
                APIConnectionError,
                OpenAIAPIError,
            ) as error:
                self._raise_provider_error(provider, error)
                raise AssertionError("unreachable")
            if not has_text:
                raise ProviderRequestError(
                    f"{provider.title()} returned no text for this request."
                )
        finally:
            client.close()

    @staticmethod
    def _validate_request(prompt: str, max_tokens: int) -> None:
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive.")
