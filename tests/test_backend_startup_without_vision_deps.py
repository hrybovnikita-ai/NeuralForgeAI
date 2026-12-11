from __future__ import annotations

import builtins

from fastapi.testclient import TestClient

from ai_engine.provider_gateway import ProviderGateway
from backend.main import create_app
from backend.vision_api import get_predictor


def test_ai_api_starts_without_optional_torchvision(monkeypatch) -> None:
    real_import = builtins.__import__

    def import_without_torchvision(name, *args, **kwargs):
        if name == "torchvision" or name.startswith("torchvision."):
            raise ModuleNotFoundError("torchvision is not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_torchvision)
    get_predictor.cache_clear()
    app = create_app(engine=object(), provider_gateway=ProviderGateway())

    with TestClient(app) as client:
        assert client.get("/api/health").json() == {
            "status": "healthy",
            "ai_engine": "ready",
        }
        assert client.get("/api/ai/providers").status_code == 200
        vision = client.get("/api/vision/status")
        assert vision.status_code == 503
        assert "Computer-vision dependencies are unavailable" in vision.json()["detail"]
