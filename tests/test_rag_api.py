from __future__ import annotations

from typing import Any, Callable

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.ai_api import router as ai_router


class FakeUsage:
    def snapshot(self) -> dict[str, dict[str, int]]:
        return {}


class FakeProviderGateway:
    def __init__(self) -> None:
        self.usage = FakeUsage()
        self.calls: list[tuple[str, str, str, int]] = []

    def providers(self) -> list[dict[str, Any]]:
        return [{"id": "local", "configured": True}]

    def list_models(self, provider: str) -> list[str]:
        return ["llm_v3"]

    def generate(
        self, provider: str, model: str, prompt: str, max_tokens: int
    ) -> dict[str, Any]:
        self.calls.append((provider, model, prompt, max_tokens))
        return {
            "provider": provider,
            "model": model,
            "response": f"answer:{prompt[:32]}",
            "usage": {
                "input_tokens": 3,
                "output_tokens": 2,
                "thoughts_tokens": 0,
                "total_tokens": 5,
            },
        }

    def stream(self, provider: str, model: str, prompt: str, max_tokens: int):
        yield {"provider": provider, "type": "text", "text": "ok"}
        yield {
            "provider": provider,
            "type": "usage",
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1,
                "thoughts_tokens": 0,
                "total_tokens": 2,
            },
        }


class FakeRAG:
    def status(self) -> dict[str, Any]:
        return {
            "documents": 3,
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "seeded": True,
        }

    def index_documents(self, documents: list[dict[str, Any]]) -> dict[str, Any]:
        return {"indexed": len(documents), "total": 3 + len(documents)}

    def augment_prompt(self, query: str, top_k: int = 3, min_score: float = 0.25) -> str:
        return f"Context:\nNeuralForge is local-first.\n\nQuestion: {query}\n\nAnswer:"

    def ask(
        self,
        query: str,
        generator: Callable[[str], str] | None = None,
        top_k: int = 3,
        min_score: float = 0.25,
    ) -> dict[str, Any]:
        prompt = self.augment_prompt(query, top_k=top_k, min_score=min_score)
        answer = generator(prompt) if generator else "retrieval only"
        return {
            "query": query,
            "answer": answer,
            "sources": [{"id": 1, "source": "neuralforge.txt", "score": 0.9}],
            "context": "NeuralForge is local-first.",
            "mode": "generation" if generator else "retrieval_only",
        }


def _app() -> FastAPI:
    application = FastAPI()
    application.include_router(ai_router)
    application.state.provider_gateway = FakeProviderGateway()
    application.state.rag_service = FakeRAG()
    return application


def test_rag_status_and_generate_with_flag():
    client = TestClient(_app())
    status = client.get("/api/ai/rag/status")
    assert status.status_code == 200
    assert status.json()["documents"] == 3

    response = client.post(
        "/api/ai/generate",
        json={
            "provider": "local",
            "model": "llm_v3",
            "prompt": "What is NeuralForge?",
            "max_tokens": 64,
            "use_rag": True,
        },
    )
    assert response.status_code == 200
    gateway = client.app.state.provider_gateway
    assert gateway.calls
    assert "Context:" in gateway.calls[0][2]


def test_rag_ask_uses_local_generator():
    client = TestClient(_app())
    response = client.post(
        "/api/ai/rag/ask",
        json={
            "query": "What is NeuralForge?",
            "provider": "local",
            "model": "llm_v3",
            "max_tokens": 64,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "generation"
    assert "answer" in body


import pytest

from ai_engine.rag.service import RAGService
from ai_engine.rag.test_rag import MockEncoder


@pytest.fixture
def rag_client(tmp_path):
    app = _app()
    app.state.rag_service = RAGService(
        db_path=tmp_path / "rag_test.sqlite3",
        embedder=MockEncoder(),
    )

    with TestClient(app) as client:
        yield client


def test_rag_upload(rag_client):
    response = rag_client.post(
        "/api/ai/rag/upload",
        files={
            "file": (
                "test.txt",
                b"NeuralForge AI test document.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["indexed"] == 1


def test_rag_index_document(rag_client):
    response = rag_client.post(
        "/api/ai/rag/index",
        json={
            "documents": [
                {
                    "source": "python.txt",
                    "text": "Python programming language."
                }
            ]
        },
    )

    assert response.status_code == 200
    assert response.json()["indexed"] == 1


def test_rag_search_document(rag_client):
    rag_client.post(
        "/api/ai/rag/index",
        json={
            "documents": [
                {
                    "source": "cuda.txt",
                    "text": "CUDA GPU acceleration."
                }
            ]
        },
    )

    response = rag_client.post(
        "/api/ai/rag/search",
        json={"query": "CUDA GPU acceleration"},
    )

    assert response.status_code == 200
    assert response.json()["sources"][0]["source"] == "cuda.txt"


def test_rag_duplicate_upload(rag_client):
    def upload():
        return rag_client.post(
            "/api/ai/rag/upload",
            files={
                "file": (
                    "duplicate.txt",
                    b"Duplicate test document.",
                    "text/plain",
                )
            },
        )

    first = upload()
    second = upload()

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["indexed"] == 1
    assert second.json()["indexed"] == 0


def test_rag_delete_document(rag_client):
    rag_client.post(
        "/api/ai/rag/index",
        json={
            "documents": [
                {
                    "source": "delete.txt",
                    "text": "Temporary document."
                }
            ]
        },
    )

    status = rag_client.get("/api/ai/rag/status").json()

    document = next(
        item for item in status["items"]
        if item["source"] == "delete.txt"
    )

    response = rag_client.delete(
        f"/api/ai/rag/documents/{document['id']}"
    )

    assert response.status_code == 200

    status = rag_client.get("/api/ai/rag/status").json()

    assert all(
        item["id"] != document["id"]
        for item in status["items"]
    )


def test_rag_delete_missing_document(rag_client):
    response = rag_client.delete(
        "/api/ai/rag/documents/999999"
    )

    assert response.status_code == 404
