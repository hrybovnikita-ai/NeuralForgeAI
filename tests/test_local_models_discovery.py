from __future__ import annotations

from pathlib import Path

from ai_engine.provider_gateway import LocalProvider, ProviderGateway


def test_local_provider_lists_llm_v3():
    root = Path(__file__).resolve().parents[1]
    provider = LocalProvider(root / "models")
    models = provider.list_models()
    assert "llm_v3" in models


def test_provider_gateway_local_configured():
    root = Path(__file__).resolve().parents[1]
    gateway = ProviderGateway(models_dir=root / "models")
    statuses = {item["id"]: item["configured"] for item in gateway.providers()}
    assert statuses["local"] is True
