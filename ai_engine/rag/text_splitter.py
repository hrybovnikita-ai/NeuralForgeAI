import argparse
import re
from ai_engine.rag.document_loader import DocumentLoader


class TextSplitter:
    def __init__(self, chunk_size=500, overlap=100):
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive")

        if not 0 <= overlap < chunk_size:
            raise ValueError("Invalid overlap")

        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text, source="unknown"):
        if not text.strip():
            return []

        words = list(re.finditer(r"\S+", text))
        chunks = []

        step = self.chunk_size - self.overlap

        for start in range(0, len(words), step):
            end = min(start + self.chunk_size, len(words))
            char_start = words[start].start()
            char_end = words[end - 1].end()
            chunk_text = text[char_start:char_end]
            chunks.append({
                "chunk_id": len(chunks),
                "source": source,
                "text": chunk_text,
                "word_count": end - start,
                "start_word": start,
                "end_word": end,
                "start_char": char_start,
                "end_char": char_end
            })

            if end == len(words):
                break

        return chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=100)

    args = parser.parse_args()

    loader = DocumentLoader()
    document = loader.load(args.file)

    splitter = TextSplitter(
        chunk_size=args.chunk_size,
        overlap=args.overlap
    )

    chunks = splitter.split(
        document["text"],
        source=document["filename"]
    )

    print("\n===== NeuralForge Text Splitter =====")
    print("Document:", document["filename"])
    print("Chunk size:", args.chunk_size)
    print("Overlap:", args.overlap)
    print("Total chunks:", len(chunks))

    for chunk in chunks:
        print(f"\nChunk {chunk['chunk_id'] + 1}")
        print("Words:", chunk["word_count"])
        print("Source:", chunk["source"])
        print("Text:", chunk["text"])