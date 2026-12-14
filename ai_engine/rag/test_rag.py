import json

import numpy as np
import pytest

from ai_engine.rag.ingestion import extract
from ai_engine.rag.hybrid import rank, terms


def test_txt_ingestion():
    result = extract("test.txt", b"NeuralForge AI")
    assert result == [("Document", "NeuralForge AI")]


def test_markdown_ingestion():
    result = extract("test.md", b"# NeuralForge")
    assert result[0][1] == "# NeuralForge"


def test_json_ingestion():
    data = json.dumps([
        {"name": "NeuralForge"},
        {"name": "Qwen"},
    ]).encode("utf-8")

    result = extract("test.json", data)

    assert len(result) == 2
    assert result[0][0] == "Record 1"
    assert "NeuralForge" in result[0][1]


def test_empty_document():
    with pytest.raises(ValueError):
        extract("empty.txt", b"")


def test_unsupported_format():
    with pytest.raises(ValueError):
        extract("test.exe", b"invalid")


def test_invalid_json():
    with pytest.raises(ValueError):
        extract("test.json", b"{invalid}")


def test_multilingual_ingestion():
    text = "Штучний інтелект. Искусственный интеллект."

    result = extract("test.txt", text.encode("utf-8"))

    assert result[0][1] == text


def test_multilingual_tokenization():
    result = terms("Python, НЕЙРОСЕТЬ, Україна!")

    assert result == ["python", "нейросеть", "україна"]


def test_empty_search():
    vector = np.array([1.0, 0.0], dtype=np.float32)

    assert rank([], "Python", vector, 3, 0.35) == []


def test_hybrid_search():
    vector = np.array([1.0, 0.0], dtype=np.float32)

    rows = [
        {
            "text": "Python programming language",
            "source": "python.txt",
            "location": "Document",
            "document_id": 1,
            "vector": vector.tobytes(),
        },
        {
            "text": "Computer hardware",
            "source": "hardware.txt",
            "location": "Document",
            "document_id": 2,
            "vector": np.array(
                [0.0, 1.0], dtype=np.float32
            ).tobytes(),
        },
    ]

    results = rank(rows, "Python", vector, 3, 0.35)

    assert len(results) == 1
    assert results[0]["source"] == "python.txt"
    assert results[0]["document_id"] == 1



from types import SimpleNamespace
from ai_engine.rag.rag_engine import RAGEngine


class MockTokenizer:
    def encode(self, text, **kwargs):
        return SimpleNamespace(
            offsets=[(i, i + 1) for i in range(len(text))]
        )


class MockEncoder:
    tokenizer = MockTokenizer()

    def encode(self, texts):
        for text in texts:
            yield np.array([1.0, 0.0], dtype=np.float32)


@pytest.fixture
def engine(tmp_path):
    return RAGEngine(
        db_path=tmp_path / "test.sqlite3",
        embedder=MockEncoder(),
    )


def test_sqlite_storage(engine):
    engine.index_documents([
        {"source": "python.txt", "text": "Python programming"}
    ])

    assert len(engine.documents()) == 1


def test_sqlite_persistence(engine):
    engine.index_documents([
        {"source": "ai.txt", "text": "Artificial intelligence"}
    ])

    reopened = RAGEngine(
        db_path=engine.path,
        embedder=MockEncoder(),
    )

    assert len(reopened.documents()) == 1


def test_duplicate_document(engine):
    document = {
        "source": "test.txt",
        "text": "NeuralForge AI"
    }

    assert engine.index_documents([document]) == 1
    assert engine.index_documents([document]) == 0


def test_delete_document(engine):
    engine.index_documents([
        {"source": "test.txt", "text": "NeuralForge AI"}
    ])

    document_id = engine.documents()[0]["id"]

    assert engine.delete(document_id)
    assert engine.documents() == []
    assert engine.search("NeuralForge") == []


def test_document_search(engine):
    engine.index_documents([
        {"source": "python.txt", "text": "Python programming"}
    ])

    results = engine.search("Python")

    assert len(results) == 1
    assert results[0]["source"] == "python.txt"


def test_rag_citations(engine):
    engine.index_documents([
        {"source": "ai.txt", "text": "Artificial intelligence"}
    ])

    result = engine.ask("Artificial intelligence")

    assert result["mode"] == "retrieval_only"
    assert "[Source 1]" in result["answer"]


def test_rag_no_results(engine):
    result = engine.ask("Unknown information")

    assert result["mode"] == "no_results"
    assert result["sources"] == []
