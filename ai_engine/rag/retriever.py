from ai_engine.rag.embeddings import EmbeddingEngine
from ai_engine.rag.vector_store import VectorStore


class SemanticRetriever:
    def __init__(self, embedding_engine, vector_store):
        self.embedding_engine = embedding_engine
        self.vector_store = vector_store

        if embedding_engine.dimension != vector_store.dimension:
            raise ValueError("Embedding dimension mismatch")

    def index_documents(self, documents):
        if not documents:
            return 0

        texts = []
        for document in documents:
            text = document.get("text", "").strip()

            if not text:
                raise ValueError("Document text is empty")

            texts.append(text)

        vectors = self.embedding_engine.encode(texts)

        self.vector_store.add(vectors, documents)

        return len(documents)

    def retrieve(self, query, top_k=5, min_score=0.25):

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not -1 <= min_score <= 1:
            raise ValueError("Invalid similarity threshold")

        query_vector = self.embedding_engine.encode(query)

        results = self.vector_store.search(
            query_vector,
            top_k=top_k
        )

        return [
            result
            for result in results
            if result["score"] >= min_score
        ]

    def build_context(self, results):
        context = []
        for index, result in enumerate(results, start=1):
            source = result.get("source", "Unknown")
            context.append(
                f"[Source {index}: {source}]\n"
                f"{result['text']}"
            )

        return "\n\n".join(context)

    def search(self, query, top_k=5, min_score=0.25):
        results = self.retrieve(
            query=query,
            top_k=top_k,
            min_score=min_score
        )

        return {
            "query": query,
            "total_results": len(results),
            "results": results,
            "context": self.build_context(results)
        }


if __name__ == "__main__":
    engine = EmbeddingEngine()
    store = VectorStore(engine.dimension)
    retriever = SemanticRetriever(engine, store)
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
            "source": "pytorch.txt",
            "text": "PyTorch is a deep learning framework."
        },
        {
            "source": "fastapi.txt",
            "text": "FastAPI is a Python framework for building APIs."
        },
        {
            "source": "food.txt",
            "text": "Pizza is a traditional Italian dish."
        }
    ]

    indexed = retriever.index_documents(documents)

    print("\n===== NeuralForge Semantic Retriever =====")
    print("Indexed documents:", indexed)

    queries = [
        "How does artificial intelligence work?",
        "What is Python?",
        "What framework is used for deep learning?",
        "How can I build an API?"
    ]

    for query in queries:
        response = retriever.search(
            query=query,
            top_k=3,
            min_score=0.25
        )

        print("\nQuery:", query)
        print("Results:", response["total_results"])

        for result in response["results"]:
            print("\nSource:", result["source"])
            print("Score:", round(result["score"], 4))
            print("Text:", result["text"])

        print("\nGenerated context:")
        print(response["context"])

    print("\nSemantic Retriever test completed!")