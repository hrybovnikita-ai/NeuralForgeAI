import argparse
import json
import time

from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from ai_engine.rag.service import RAGService
from ai_engine.rag_evaluation.benchmark import load_benchmark
from ai_engine.rag_evaluation.metrics import evaluate_retrieval


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports" / "rag_evaluation"


def aggregate(results):
    if not results:
        return {}

    return {
        "queries": len(results),
        "precision": mean(r["precision"] for r in results),
        "recall": mean(r["recall"] for r in results),
        "mrr": mean(r["reciprocal_rank"] for r in results),
        "ndcg": mean(r["ndcg"] for r in results),
        "hit_rate": mean(r["hit_rate"] for r in results),
        "avg_latency_ms": mean(
            r["latency_ms"] for r in results
        ),
    }


def run_evaluation(top_k=3):
    if top_k < 1:
        raise ValueError("top_k must be positive")

    service = RAGService()
    service.ensure_seeded()

    cases = load_benchmark()
    results = []

    available = {
        doc["source"]
        for doc in service.engine.documents()
    }

    required = {
        source
        for case in cases
        for source in case.relevant
    }

    missing = required - available

    if missing:
        raise RuntimeError(
            f"Missing benchmark documents: {sorted(missing)}"
        )

    # Warm up the CPU embedding model.
    service.engine.search(cases[0].query, top_k=top_k)

    for case in cases:
        start = time.perf_counter()

        sources = service.engine.search(
            case.query,
            top_k=top_k,
        )

        latency = (time.perf_counter() - start) * 1000

        retrieved = [
            source["source"] for source in sources
        ]

        metrics = evaluate_retrieval(
            retrieved,
            case.relevant,
            k=top_k,
        )

        result = {
            "id": case.id,
            "query": case.query,
            "language": case.language,
            "expected": list(case.relevant),
            "retrieved": retrieved,
            "latency_ms": round(latency, 3),
            **metrics,
        }

        results.append(result)

        print(
            f"[{case.language.upper()}] "
            f"{case.id} | "
            f"Hit: {metrics['hit_rate']:.0f} | "
            f"RR: {metrics['reciprocal_rank']:.4f} | "
            f"{latency:.2f} ms"
        )

    languages = sorted({
        result["language"] for result in results
    })

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "top_k": top_k,
        "summary": aggregate(results),
        "languages": {
            language: aggregate([
                result for result in results
                if result["language"] == language
            ])
            for language in languages
        },
        "results": results,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    path = REPORT_DIR / f"rag_eval_{timestamp}.json"

    path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== RAG EVALUATION SUMMARY ===")
    print(json.dumps(report["summary"], indent=2))
    print(f"\nReport saved: {path}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    run_evaluation(top_k=args.top_k)
