import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingEngine:
    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, device="cpu"):
        self.model = SentenceTransformer(
            self.MODEL_NAME,
            device=device
        )

        self.dimension = (
           self.model.get_embedding_dimension()
        )

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]

        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Text cannot be empty")

        vectors = self.model.encode(
            texts,
            batch_size=8,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        return np.asarray(vectors, dtype=np.float32)

    def similarity(self, text_a, text_b):
        vectors = self.encode([text_a, text_b])
        return float(
            np.dot(vectors[0], vectors[1])
        )

    def model_info(self):
        return {
            "model": self.MODEL_NAME,
            "dimension": self.dimension,
            "device": str(self.model.device),
            "max_sequence_length": self.model.max_seq_length
        }


if __name__ == "__main__":
    engine = EmbeddingEngine()
    print("\n===== NeuralForge Embedding Engine =====")

    for key, value in engine.model_info().items():
        print(f"{key}: {value}")

    texts = [
        "Artificial intelligence uses neural networks.",
        "Machine learning uses neural networks.",
        "Pizza is a popular Italian dish."
    ]

    vectors = engine.encode(texts)

    print("\nEmbedding shape:", vectors.shape)
    print("\nFirst 10 vector values:")
    print(vectors[0][:10])
    print("\n===== Semantic Similarity =====")
    print(
        "AI vs Machine Learning:",
        engine.similarity(texts[0], texts[1])
    )
    print(
        "AI vs Pizza:",
        engine.similarity(texts[0], texts[2])
    )