"""Exercise the registered routes without opening weights or using a GPU."""

import asyncio
import json
from unittest.mock import Mock

import pytest
import torch
from fastapi.testclient import TestClient

from ai_engine.inference_engine.model_loader import ModelLoader
from backend.main import create_app

BASE = "/api/inference"
MODEL = "qwen-base"
BODY = {"model_id": MODEL, "prompt": "Hello"}


@pytest.fixture
def client(monkeypatch):
    model = Mock()
    model.generate.return_value = "Hello world"
    model.stream.side_effect = lambda *args, **kwargs: iter(["Hello", "Hello world"])

    def fake_load(loader, model_id):
        loader._model_id = model_id
        return model

    monkeypatch.setattr(ModelLoader, "load", fake_load)
    monkeypatch.setattr(ModelLoader, "unload", lambda self: setattr(self, "_model_id", None))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    app = create_app(engine=object())
    service = app.state.inference.service
    monkeypatch.setattr(service.gpu_manager, "get_gpu_status", lambda: {"status": "online"})
    monkeypatch.setattr(service.gpu_manager, "get_training_status", lambda: {
        "status": "online", "training_detected": False,
    })
    with TestClient(app) as http:
        yield http


def test_discovery(client):
    assert client.get(BASE + "/status").json()["version"] == "2.0.0"
    assert client.get(BASE + "/summary").json()["health"]["status"] == "online"
    assert MODEL in [m["model_id"] for m in client.get(BASE + "/models").json()]
    assert client.get(BASE + "/gpu").json()["mode"] == "read_only"
    cache = client.get(BASE + "/cache?sequence_length=128&batch_size=2").json()
    assert cache["estimated_bytes"] == 2 * 28 * 2 * 128 * 128 * 2 * 2
    assert client.get(BASE + "/runtime").json()["loaded_model"] is None


def test_lifecycle(client):
    assert client.post(BASE + "/load", json={"model_id": MODEL}).json()["loaded_model"] == MODEL
    result = client.post(BASE + "/generate", json={"prompt": "Hi", "temperature": 0})
    assert result.json()["response"] == "Hello world"
    report = client.post(BASE + "/benchmark", json={**BODY, "runs": 2}).json()
    assert len(report["results"]) == 2
    assert client.get(BASE + "/runtime").json()["completed_requests"] == 3
    assert client.post(BASE + "/unload").json()["status"] == "unloaded"
    assert client.get(BASE + "/runtime").json()["loaded_model"] is None


def test_stream(client):
    response = client.post(BASE + "/stream", json=BODY)
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = response.text.strip().split("\n\n")
    events = [json.loads(frame.split("data: ")[1]) for frame in frames]
    assert [event["event"] for event in events] == ["start", "chunk", "chunk", "complete"]
    assert events[2]["delta"] == " world"
    assert events[-1]["response"] == "Hello world"


@pytest.mark.parametrize("path,body", [
    ("generate", {"prompt": " "}), ("stream", {"prompt": "x" * 16001}),
    ("generate", {"max_new_tokens": 4097}), ("generate", {"temperature": -1}),
    ("stream", {"top_p": 0}), ("stream", {"top_k": True}),
    ("benchmark", {"runs": 11}), ("generate", {"device": "cpu"}),
])
def test_validation(client, path, body):
    assert client.post(BASE + "/" + path, json={**BODY, **body}).status_code == 422


def test_invalid_model_and_cache(client):
    assert client.get(BASE + "/cache?batch_size=0").status_code == 422
    assert client.get(BASE + "/cache?model_id=unknown").status_code == 404
    assert client.post(BASE + "/load", json={"model_id": "../file"}).status_code == 404


@pytest.mark.parametrize("path", ["generate", "stream", "benchmark", "load"])
@pytest.mark.parametrize("training,free", [(True, 16000), (False, 256), (None, 16000)])
def test_gpu_blocked_before_loading(client, monkeypatch, path, training, free):
    service = client.app.state.inference.service
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(service.gpu_manager, "get_gpu_status", lambda: {
        "status": "online", "gpus": [{"index": 0, "memory_free_mb": free}],
    })
    monkeypatch.setattr(service.gpu_manager, "get_training_status", lambda: {
        "status": "online", "training_detected": training,
    })
    load = Mock()
    monkeypatch.setattr(service.loader, "load", load)
    body = {"model_id": MODEL} if path == "load" else BODY
    assert client.post(BASE + "/" + path, json=body).status_code == 503
    load.assert_not_called()


def test_failures_do_not_leak_details(client, monkeypatch):
    service = client.app.state.inference.service
    monkeypatch.setattr(service.loader, "load", Mock(side_effect=RuntimeError("secret")))
    response = client.post(BASE + "/generate", json=BODY)
    assert response.status_code == 503 and "secret" not in response.text
    stream = client.post(BASE + "/stream", json=BODY)
    assert "event: error" in stream.text and "secret" not in stream.text
    stats = client.get(BASE + "/runtime").json()
    assert stats["active_requests"] == 0
    assert stats["error_requests"] == 2 and stats["cancelled_requests"] == 0


@pytest.mark.parametrize("free_after,expected", [(6900, 200), (3500, 503)])
def test_switch_rechecks_vram_after_eviction(client, monkeypatch, free_after, expected):
    service = client.app.state.inference.service
    service.loader._model_id = "qwen-lora-v1"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    readings = []

    def gpu_status():
        free = 3500 if service.loader.loaded_model_id else free_after
        readings.append(free)
        return {"status": "online", "gpus": [{"index": 0, "memory_free_mb": free}]}

    monkeypatch.setattr(service.gpu_manager, "get_gpu_status", gpu_status)
    response = client.post(BASE + "/load", json={"model_id": MODEL})
    assert response.status_code == expected
    assert readings == [3500, free_after]
    assert service.loader.loaded_model_id == (MODEL if expected == 200 else None)


def test_disconnect_releases_model(client):
    # TestClient buffers SSE, so send a disconnect directly at the ASGI boundary.
    async def run():
        disconnect = asyncio.Event()
        sent = False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": json.dumps(BODY).encode()}
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if b"event: chunk" in message.get("body", b""):
                assert client.post(BASE + "/unload").status_code == 409
                disconnect.set()
                await asyncio.sleep(5)

        await client.app({
            "type": "http", "method": "POST", "path": BASE + "/stream",
            "headers": [(b"content-type", b"application/json")], "query_string": b"",
            "scheme": "http", "http_version": "1.1", "asgi": {"spec_version": "2.3"},
        }, receive, send)
        assert disconnect.is_set()

    asyncio.run(asyncio.wait_for(run(), timeout=3))
    runtime = client.get(BASE + "/runtime").json()
    assert runtime["failed_requests"] == 1 and not runtime["busy"]
    assert runtime["cancelled_requests"] == 1 and runtime["error_requests"] == 0
    assert client.post(BASE + "/unload").status_code == 200
