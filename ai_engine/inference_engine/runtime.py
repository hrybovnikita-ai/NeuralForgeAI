"""Local inference runtime for NeuralForge AI."""

from __future__ import annotations

import threading
import time
import uuid

from dataclasses import dataclass, asdict

from .config import GenerationConfig, InferenceConfig
from .model_loader import ModelLoader


@dataclass
class InferenceResult:
    request_id: str
    model_id: str
    response: str
    elapsed_seconds: float
    output_characters: int
    status: str = "completed"

    def to_dict(self) -> dict:
        return asdict(self)


class InferenceRuntime:

    def __init__(
        self,
        config: InferenceConfig | None = None,
        loader: ModelLoader | None = None,
    ):
        self.config = config or InferenceConfig()
        self.loader = loader or ModelLoader(self.config)

        self._lock = threading.Lock()
        self._stats_lock = threading.Lock()

        self.total_requests = 0
        self.completed_requests = 0
        self.failed_requests = 0
        self.cancelled_requests = 0
        self.active_requests = 0

    def validate_prompt(self, prompt: str) -> str:
        if not isinstance(prompt, str):
            raise TypeError("Prompt must be a string")

        prompt = prompt.strip()

        if not prompt:
            raise ValueError("Prompt cannot be empty")

        if len(prompt) > self.config.max_prompt_chars:
            raise ValueError("Prompt is too long")

        return prompt

    def generate(
        self,
        prompt: str,
        model_id: str | None = None,
        generation_config: GenerationConfig | None = None,
    ) -> InferenceResult:

        prompt = self.validate_prompt(prompt)
        model_id = model_id or self.config.default_model
        generation = generation_config or GenerationConfig()

        self.loader.get_spec(model_id)

        request_id = str(uuid.uuid4())

        with self._lock:
            started_at = time.perf_counter()

            with self._stats_lock:
                self.total_requests += 1
                self.active_requests += 1

            try:
                model = self.loader.load(model_id)

                response = model.generate(
                    prompt,
                    **generation.to_dict(),
                )

                if not isinstance(response, str):
                    raise TypeError("Invalid model response")

                elapsed = time.perf_counter() - started_at

                result = InferenceResult(
                    request_id=request_id,
                    model_id=model_id,
                    response=response,
                    elapsed_seconds=round(elapsed, 4),
                    output_characters=len(response),
                )

                with self._stats_lock:
                    self.completed_requests += 1

                return result

            except Exception:
                with self._stats_lock:
                    self.failed_requests += 1

                raise

            finally:
                with self._stats_lock:
                    self.active_requests -= 1

    def unload(self) -> None:
        with self._lock:
            self.loader.unload()

    def status(self) -> dict:
        with self._stats_lock:
            return {
                "status": "online",
                "total_requests": self.total_requests,
                "completed_requests": self.completed_requests,
                "failed_requests": self.failed_requests,
                "cancelled_requests": self.cancelled_requests,
                "error_requests": self.failed_requests - self.cancelled_requests,
                "active_requests": self.active_requests,
                "loaded_model": self.loader.loaded_model_id,
                "busy": self._lock.locked(),
            }


if __name__ == "__main__":
    import json
    runtime = InferenceRuntime()
    print(
        json.dumps(
            runtime.status(),
            indent=2,
        )
    )
