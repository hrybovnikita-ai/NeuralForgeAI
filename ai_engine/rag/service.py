"""Process-level RAG helper wired to ProviderGateway generators."""

from __future__ import annotations

from .rag_engine import RAGEngine
from .setup_encoder import MODEL


DEFAULT_DOCS = [
    {
        "source": "neuralforge_overview.txt",
        "text": (
            "NeuralForge AI is a local-first artificial intelligence platform "
            "built with Python, PyTorch, FastAPI and React. It includes Chat Studio, "
            "custom NeuralForge LLM v3 training, Qwen LoRA fine-tuning, and a multilingual hybrid RAG engine."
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
    def __init__(self, db_path=None, embedder=None):
        self.engine = RAGEngine(db_path=db_path, embedder=embedder)

    def ensure_seeded(self):
        with self.engine.db() as conn:
            if conn.execute("SELECT 1 FROM settings WHERE key='seeded'").fetchone():
                return
        self.engine._store([(d["source"], [("Document", d["text"])]) for d in DEFAULT_DOCS], seed=True)

    def index_documents(self, documents):
        added = self.engine.index_documents(documents)
        return {"indexed": added, "total": len(self.engine.documents())}

    def status(self):
        self.ensure_seeded()
        docs = self.engine.documents()
        return dict(documents=len(docs), chunks=sum(doc["chunks"] for doc in docs),
                    embedding_model=MODEL, seeded=True, items=docs)

    def ask(self, query, generator=None, top_k=3, min_score=.35):
        self.ensure_seeded()
        return self.engine.ask(query, top_k, min_score, generator)

    def prepare(self, query, top_k=3, min_score=.35):
        self.ensure_seeded()
        return self.engine.prepare(query, top_k, min_score)

    def augment_prompt(self, query, top_k=3, min_score=.35):
        return self.prepare(query, top_k, min_score)[0]
