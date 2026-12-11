import json
from pathlib import Path
import faiss
import numpy as np


class VectorStore:
    def __init__(self, dimension=384):
        if dimension <= 0:
            raise ValueError("Invalid dimension")

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.documents = []

    def prepare_vectors(self, vectors):
        vectors = np.array(
            vectors,
            dtype=np.float32,
            order="C",
            copy=True
        )

        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        if vectors.ndim != 2:
            raise ValueError("Invalid vector shape")

        if vectors.shape[1] != self.dimension:
            raise ValueError("Invalid vector dimension")

        if not np.isfinite(vectors).all():
            raise ValueError("Invalid vector values")

        if np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Zero vector is not allowed")

        faiss.normalize_L2(vectors)

        return vectors

    def add(self, vectors, documents):

        vectors = self.prepare_vectors(vectors)

        if len(vectors) != len(documents):
            raise ValueError("Vector/document count mismatch")

        if not len(documents):
            return

        self.index.add(vectors)
        self.documents.extend(
            dict(document) for document in documents
        )

    def search(self, query_vector, top_k=5):

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if self.index.ntotal == 0:
            return []

        query = self.prepare_vectors(query_vector)

        if len(query) != 1:
            raise ValueError("Expected one query vector")

        top_k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query,
            top_k
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index < 0:
                continue

            results.append({
                **self.documents[int(index)],
                "score": float(score)
            })

        return results

    def save(self, directory):

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(directory / "index.faiss")
        )

        with open(
            directory / "metadata.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                {
                    "dimension": self.dimension,
                    "documents": self.documents
                },
                file,
                ensure_ascii=False,
                indent=2
            )

    @classmethod
    def load(cls, directory):

        directory = Path(directory)

        with open(
            directory / "metadata.json",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        store = cls(metadata["dimension"])

        store.index = faiss.read_index(
            str(directory / "index.faiss")
        )

        store.documents = metadata["documents"]

        if store.index.d != store.dimension:
            raise ValueError("Index dimension mismatch")

        if store.index.ntotal != len(store.documents):
            raise ValueError("Index metadata mismatch")

        return store

    def statistics(self):

        return {
            "dimension": self.dimension,
            "total_vectors": self.index.ntotal,
            "total_documents": len(self.documents),
            "index_type": "IndexFlatIP",
            "metric": "cosine_similarity"
        }


if __name__ == "__main__":

    from tempfile import TemporaryDirectory
    from ai_engine.rag.embeddings import EmbeddingEngine

    engine = EmbeddingEngine()

    documents = [
        {
            "source": "ai.txt",
            "text": "Artificial intelligence uses neural networks."
        },
        {
            "source": "python.txt",
            "text": "Python is a popular programming language."
        },
        {
            "source": "food.txt",
            "text": "Pizza is a traditional Italian dish."
        }
    ]

    vectors = engine.encode([
        document["text"]
        for document in documents
    ])

    store = VectorStore(engine.dimension)
    store.add(vectors, documents)

    print("\n===== NeuralForge Vector Store =====")

    for key, value in store.statistics().items():
        print(f"{key}: {value}")

    query = "How does artificial intelligence work?"
    query_vector = engine.encode(query)

    print("\nQuery:", query)

    results = store.search(query_vector, top_k=3)

    for rank, result in enumerate(results, start=1):

        print(f"\nResult {rank}")
        print("Score:", round(result["score"], 4))
        print("Source:", result["source"])
        print("Text:", result["text"])

    with TemporaryDirectory() as directory:

        store.save(directory)
        restored = VectorStore.load(directory)

        assert restored.index.ntotal == 3
        assert restored.search(query_vector, 1)[0]["source"] == "ai.txt"

        print("\nSave/load test passed!")

    print("Vector Store test completed!")