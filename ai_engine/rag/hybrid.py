"""Local multilingual embeddings and deterministic second-stage ranking."""
from collections import Counter
from functools import lru_cache
import math
import re
import unicodedata

import numpy as np

from .setup_encoder import CACHE


class CPUEncoder:
    def __init__(self):
        from tokenizers import Tokenizer
        import onnxruntime as ort

        if not (CACHE / "model_quantized.onnx").exists() or not (CACHE / "tokenizer.json").exists():
            raise RuntimeError("Install the local encoder with python ai_engine/rag/setup_encoder.py")
        self.tokenizer = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(CACHE / "model_quantized.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def encode(self, texts):
        for start in range(0, len(texts), 8):
            batch = [self.tokenizer.encode(text).ids for text in texts[start:start+8]]
            batch = [ids if len(ids) <= 128 else ids[:127] + [ids[-1]] for ids in batch]
            width = max(map(len, batch))
            ids = np.array([row + [1] * (width - len(row)) for row in batch], dtype=np.int64)
            mask = (ids != 1).astype(np.int64)
            hidden, = self.session.run(None, {"input_ids": ids, "attention_mask": mask,
                                                "token_type_ids": np.zeros_like(ids)})
            pooled = (hidden * mask[:, :, None].astype(np.float32)).sum(axis=1)
            pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)
            yield from pooled


@lru_cache(maxsize=1)
def encoder():
    return CPUEncoder()


def terms(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def rank(rows, query, vector, top_k, min_score):
    if not rows:
        return []
    words = terms(query)
    wanted = set(words)
    tokens = [terms(row["text"]) for row in rows]
    avg = max(1, sum(map(len, tokens)) / len(rows))
    df = Counter(term for doc in tokens for term in wanted.intersection(doc))
    candidates = []
    for i, (row, doc) in enumerate(zip(rows, tokens)):
        tf = Counter(doc)
        cosine = float(np.dot(vector, np.frombuffer(row["vector"], dtype=np.float32)))
        bm25 = sum(math.log1p((len(rows) - df[t] + .5) / (df[t] + .5))
                   * tf[t] * 2.2 / (tf[t] + 1.2 * (.25 + .75 * len(doc) / avg))
                   for t in wanted.intersection(tf))
        if cosine >= min_score or bm25 > 0:
            candidates.append((.65 * cosine + .35 * bm25 / (1 + bm25), i))

    # Rerank the strongest candidates by ordered phrase and term coverage.
    reranked = []
    for base, i in sorted(candidates, reverse=True)[:max(30, top_k * 4)]:
        doc = tokens[i]
        phrase = bool(words) and f" {' '.join(words)} " in f" {' '.join(doc)} "
        coverage = len(wanted.intersection(doc)) / max(1, len(wanted))
        reranked.append((.75 * base + .15 * coverage + .10 * phrase, i))
    hits = []
    seen = set()
    for score, i in sorted(reranked, reverse=True):
        row = rows[i]
        if row["text"] in seen:
            continue
        seen.add(row["text"])
        hits.append(dict(id=len(hits)+1, source=row["source"], location=row["location"],
                         text=row["text"], score=round(score, 4), document_id=row["document_id"]))
        if len(hits) == top_k:
            break
    return hits
