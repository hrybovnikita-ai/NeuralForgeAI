from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.llm_training_api import router


def test_llm_training_dashboard_and_verify():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    dash = client.get("/api/llm-training/dashboard")
    assert dash.status_code == 200
    body = dash.json()
    assert "gpu" in body
    assert "checkpoints" in body
    assert body["can_start_gpu_job"] is True or body["active_training"]["active"] is True

    verify = client.get("/api/llm-training/verify")
    assert verify.status_code == 200
    assert verify.json()["checkpoint"]["compatible"] is True
    assert verify.json()["checkpoint"]["step"] == 1000

    active = client.get("/api/llm-training/active")
    assert active.status_code == 200
    assert "active" in active.json()


def test_hallucination_probe_catalog():
    from ai_engine.llm_v3.eval_benchmarks import HALLUCINATION_PROBES, BENCHMARK_PROMPTS

    langs = {p["language"] for p in HALLUCINATION_PROBES}
    assert langs == {"en", "ru", "uk"}
    assert {p["language"] for p in BENCHMARK_PROMPTS} == {"en", "ru", "uk"}
