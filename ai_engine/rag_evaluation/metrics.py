import math
from typing import Sequence


def precision_at_k(
    retrieved: Sequence[str],
    relevant: Sequence[str],
    k: int = 5,
) -> float:
    if k <= 0:
        return 0.0

    hits = set(retrieved[:k]) & set(relevant)
    return len(hits) / k


def recall_at_k(
    retrieved: Sequence[str],
    relevant: Sequence[str],
    k: int = 5,
) -> float:
    if not relevant or k <= 0:
        return 0.0

    hits = set(retrieved[:k]) & set(relevant)
    return len(hits) / len(set(relevant))


def reciprocal_rank(
    retrieved: Sequence[str],
    relevant: Sequence[str],
) -> float:
    relevant_set = set(relevant)

    for rank, document in enumerate(retrieved, start=1):
        if document in relevant_set:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    retrieved: Sequence[str],
    relevant: Sequence[str],
    k: int = 5,
) -> float:
    if k <= 0 or not relevant:
        return 0.0

    relevant_set = set(relevant)
    seen = set()
    dcg = 0.0

    for rank, document in enumerate(retrieved[:k], start=1):
        if document in relevant_set and document not in seen:
            dcg += 1.0 / math.log2(rank + 1)

        seen.add(document)

    ideal_count = min(k, len(relevant_set))

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg if idcg else 0.0


def hit_rate(
    retrieved: Sequence[str],
    relevant: Sequence[str],
    k: int = 5,
) -> float:
    if k <= 0:
        return 0.0

    return float(
        bool(set(retrieved[:k]) & set(relevant))
    )


def evaluate_retrieval(
    retrieved: Sequence[str],
    relevant: Sequence[str],
    k: int = 5,
) -> dict[str, float]:

    return {
        "precision": precision_at_k(retrieved, relevant, k),
        "recall": recall_at_k(retrieved, relevant, k),
        "reciprocal_rank": reciprocal_rank(retrieved[:k], relevant)
        if k > 0 else 0.0,
        "ndcg": ndcg_at_k(retrieved, relevant, k),
        "hit_rate": hit_rate(retrieved, relevant, k),
    }
