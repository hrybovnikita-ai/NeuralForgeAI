"""Inference performance benchmark."""

from __future__ import annotations
import statistics
import time
import uuid
from .config import GenerationConfig
from .streaming import StreamingEngine


class InferenceBenchmark:
    VERSION = "1.0.0"

    def __init__(self, streaming: StreamingEngine):
        self.streaming = streaming

    def run(
        self,
        model_id: str,
        prompt: str = "Explain artificial intelligence briefly.",
        runs: int = 3,
        max_new_tokens: int = 64,
    ) -> dict:

        if type(runs) is not int or not 1 <= runs <= 10:
            raise ValueError("Runs must be between 1 and 10")

        config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )

        results = []
        benchmark_id = str(uuid.uuid4())

        for index in range(runs):
            started = time.perf_counter()
            completed = None

            events = self.streaming.stream(
                prompt,
                model_id,
                config,
            )

            try:
                for event in events:
                    if event["event"] == "error":
                        raise RuntimeError(
                            event["message"]
                        )

                    if event["event"] == "complete":
                        completed = event

            finally:
                events.close()

            if completed is None:
                raise RuntimeError(
                    "Benchmark generation did not complete"
                )

            elapsed = time.perf_counter() - started
            characters = completed["output_characters"]

            results.append({
                "run": index + 1,
                "elapsed_seconds": round(elapsed, 4),
                "first_chunk_seconds": completed.get(
                    "first_chunk_seconds"
                ),
                "output_characters": characters,
                "characters_per_second": round(
                    characters / max(elapsed, 1e-9),
                    4,
                ),
                "chunks": completed["chunks"],
            })

        latencies = [
            item["elapsed_seconds"]
            for item in results
        ]

        first_chunks = [
            item["first_chunk_seconds"]
            for item in results
            if item["first_chunk_seconds"] is not None
        ]

        speeds = [
            item["characters_per_second"]
            for item in results
        ]

        return {
            "status": "completed",
            "version": self.VERSION,
            "benchmark_id": benchmark_id,
            "model_id": model_id,
            "runs": runs,
            "max_new_tokens": max_new_tokens,
            "average_latency_seconds": round(
                statistics.mean(latencies), 4
            ),
            "min_latency_seconds": min(latencies),
            "max_latency_seconds": max(latencies),
            "average_first_chunk_seconds": (
                round(statistics.mean(first_chunks), 4)
                if first_chunks else None
            ),
            "average_characters_per_second": round(
                statistics.mean(speeds), 4
            ),
            "results": results,
        }
