"""Process-level RAG helper wired to ProviderGateway generators."""

from __future__ import annotations

from typing import Any, Callable


DEFAULT_DOCS = [
    {
        "source": "neuralforge_overview.txt",
        "text": (
            "NeuralForge AI is a local-first artificial intelligence platform "
            "built with Python, PyTorch, FastAPI and React. It includes Chat Studio, "
            "custom NeuralForge LLM v3 training, Qwen LoRA fine-tuning, and a FAISS RAG engine."
        ),
    },
    {
        "source": "llm_v3.txt",
        "text": (
            "NeuralForge LLM v3 is a custom GQA+RoPE transformer trained locally. "
            "It supports multilingual English, Russian and Ukrainian corpora, "
            "continued pretraining with checkpoint resume, and supervised fine-tuning."
        ),
    },
    {
        "source": "qwen_lora.txt",
        "text": (
            "The Qwen2.5-1.5B-Instruct LoRA engine uses Transformers, PEFT and TRL. "
            "It is optimized for RTX 4060 Ti 8GB with bf16 LoRA and optional 4-bit QLoRA "
            "when bitsandbytes is available. No paid APIs are required."
        ),
    },
]


class RAGService:
    def __init__(self) -> None:
        from ai_engine.rag.rag_engine import RAGEngine

        self.engine = RAGEngine()
        self._seeded = False

    def _doc_count(self) -> int:
        return int(self.engine.vector_store.statistics()["total_documents"])

    def ensure_seeded(self) -> None:
        if self._seeded:
            return
        if self._doc_count() == 0:
            self.engine.index_documents(DEFAULT_DOCS)
        self._seeded = True

    def index_documents(self, documents: list[dict[str, Any]]) -> dict[str, Any]:
        added = self.engine.index_documents(documents)
        self._seeded = True
        return {"indexed": added, "total": self._doc_count()}

    def status(self) -> dict[str, Any]:
        self.ensure_seeded()
        return {
            "documents": self._doc_count(),
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "seeded": self._seeded,
        }

    def ask(
        self,
        query: str,
        generator: Callable[[str], str] | None = None,
        top_k: int = 3,
        min_score: float = 0.25,
    ) -> dict[str, Any]:
        self.ensure_seeded()
        previous = self.engine.generator
        try:
            if generator is not None:
                self.engine.generator = generator
            return self.engine.ask(query, top_k=top_k, min_score=min_score)
        finally:
            self.engine.generator = previous

    def augment_prompt(self, query: str, top_k: int = 3, min_score: float = 0.25) -> str:
        self.ensure_seeded()
        response = self.engine.retriever.search(
            query=query, top_k=top_k, min_score=min_score
        )
        if not response["results"]:
            return query
        return self.engine.build_prompt(query, response["context"])
