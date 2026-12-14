"""Streaming inference for NeuralForge AI."""

from __future__ import annotations

import json
import logging
import time
import uuid

from typing import Iterator
from .config import GenerationConfig
from .runtime import InferenceRuntime

logger = logging.getLogger(__name__)

class StreamingEngine:

    def __init__(self, runtime: InferenceRuntime):
        self.runtime = runtime

    def stream(
        self,
        prompt: str,
        model_id: str | None = None,
        generation_config: GenerationConfig | None = None,
    ) -> Iterator[dict]:

        prompt = self.runtime.validate_prompt(prompt)

        model_id = (
            model_id
            or self.runtime.config.default_model
        )

        config = generation_config or GenerationConfig()

        self.runtime.loader.get_spec(model_id)

        request_id = str(uuid.uuid4())

        with self.runtime._lock:
            started_at = time.perf_counter()

            previous_text = ""
            first_chunk_seconds = None
            chunk_count = 0
            generator = None
            completed = False
            cancelled = False

            with self.runtime._stats_lock:
                self.runtime.total_requests += 1
                self.runtime.active_requests += 1

            try:
                yield {
                    "event": "start",
                    "request_id": request_id,
                    "model_id": model_id,
                }

                model = self.runtime.loader.load(model_id)

                generator = model.stream(
                    prompt,
                    **config.to_dict(),
                )

                for text in generator:
                    if not isinstance(text, str):
                        raise TypeError("Invalid stream response")

                    if text == previous_text:
                        continue

                    if first_chunk_seconds is None:
                        first_chunk_seconds = (
                            time.perf_counter() - started_at
                        )

                    is_append = text.startswith(previous_text)

                    delta = (
                        text[len(previous_text):]
                        if is_append
                        else ""
                    )

                    previous_text = text
                    chunk_count += 1

                    yield {
                        "event": "chunk",
                        "request_id": request_id,
                        "model_id": model_id,
                        "delta": delta,
                        "text": text,
                        "replace": not is_append,
                        "chunk_index": chunk_count,
                    }

                elapsed = time.perf_counter() - started_at

                completed = True

                with self.runtime._stats_lock:
                    self.runtime.completed_requests += 1

                yield {
                    "event": "complete",
                    "request_id": request_id,
                    "model_id": model_id,
                    "response": previous_text,
                    "elapsed_seconds": round(elapsed, 4),
                    "first_chunk_seconds": (
                        round(first_chunk_seconds, 4)
                        if first_chunk_seconds is not None
                        else None
                    ),
                    "chunks": chunk_count,
                    "output_characters": len(previous_text),
                }

            except GeneratorExit:
                cancelled = not completed
                raise
            except Exception as error:
                logger.exception("Stream failed for model=%s request=%s", model_id, request_id)
                yield {
                    "event": "error",
                    "request_id": request_id,
                    "model_id": model_id,
                    "error_type": type(error).__name__,
                    "message": "Model generation failed",
                }

            finally:
                try:
                    if generator is not None:
                        close = getattr(generator, "close", None)

                        if callable(close):
                            close()
                finally:
                    with self.runtime._stats_lock:
                        if not completed:
                            # Preserve the legacy count of all unfinished requests.
                            self.runtime.failed_requests += 1
                            if cancelled:
                                self.runtime.cancelled_requests += 1

                        self.runtime.active_requests -= 1

    def stream_sse(
        self,
        prompt: str,
        model_id: str | None = None,
        generation_config: GenerationConfig | None = None,
    ) -> Iterator[str]:

        events = self.stream(
            prompt,
            model_id,
            generation_config,
        )

        try:
            for event in events:
                payload = json.dumps(
                    event,
                    ensure_ascii=False,
                    allow_nan=False,
                )

                yield (
                    f"event: {event['event']}\n"
                    f"data: {payload}\n\n"
                )
        finally:
            events.close()
