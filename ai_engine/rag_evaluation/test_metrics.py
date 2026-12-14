import pytest

from ai_engine.rag_evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k,
    hit_rate,
    evaluate_retrieval,
)


def test_precision():
    assert precision_at_k(
        ["a", "b", "c"], ["a", "b"], 3
    ) == pytest.approx(2 / 3)


def test_recall():
    assert recall_at_k(
        ["a", "b"], ["a", "b", "c"], 2
    ) == pytest.approx(2 / 3)


def test_reciprocal_rank():
    assert reciprocal_rank(
        ["x", "a", "b"], ["a"]
    ) == 0.5


def test_ndcg_perfect():
    assert ndcg_at_k(
        ["a", "b"], ["a", "b"], 2
    ) == pytest.approx(1.0)


def test_ndcg_wrong_order():
    score = ndcg_at_k(
        ["x", "a", "b"], ["a", "b"], 3
    )
    assert 0 < score < 1


def test_hit_rate():
    assert hit_rate(["a", "b"], ["b"], 2) == 1.0


def test_no_results():
    result = evaluate_retrieval([], ["a"])

    assert all(value == 0 for value in result.values())


def test_no_relevant_documents():
    result = evaluate_retrieval(["a"], [])

    assert all(value == 0 for value in result.values())


def test_duplicate_results():
    assert precision_at_k(
        ["a", "a"], ["a"], 2
    ) == 0.5


def test_invalid_k():
    result = evaluate_retrieval(["a"], ["a"], k=0)

    assert all(value == 0 for value in result.values())


def test_perfect_retrieval():
    result = evaluate_retrieval(
        ["a", "b", "c"],
        ["a", "b", "c"],
        k=3,
    )

    assert all(
        value == pytest.approx(1.0)
        for value in result.values()
    )


def test_ndcg_duplicates():
    score = ndcg_at_k(
        ["a", "a", "b"], ["a", "b"], 3
    )
    assert 0 < score < 1
