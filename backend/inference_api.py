"""HTTP interface to the local inference engine."""

import logging
from contextlib import contextmanager
from threading import Lock
from typing import Annotated

import anyio
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ai_engine.inference_engine.config import (
    GenerationConfig, InferenceConfig, MODEL_REGISTRY,
)
from ai_engine.inference_engine.service import InferenceService

router = APIRouter(prefix="/api/inference", tags=["Inference"])
logger = logging.getLogger(__name__)

ModelId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
Prompt = Annotated[str, StringConstraints(
    strip_whitespace=True, min_length=1, max_length=InferenceConfig.max_prompt_chars
)]
TokenLimit = Annotated[int, Field(ge=1, le=4096)]


class LoadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    model_id: ModelId


class GenerateRequest(LoadRequest):
    model_id: ModelId | None = None
    prompt: Prompt
    max_new_tokens: TokenLimit = GenerationConfig.max_new_tokens
    temperature: float = Field(GenerationConfig.temperature, ge=0, le=2)
    top_k: int = Field(GenerationConfig.top_k, ge=0, le=200)
    top_p: float = Field(GenerationConfig.top_p, gt=0, le=1)
    system: str = Field(GenerationConfig.system, max_length=InferenceConfig.max_prompt_chars)

    def options(self):
        return GenerationConfig(**self.model_dump(exclude={"prompt", "model_id"}))


class BenchmarkRequest(LoadRequest):
    prompt: Prompt = "Explain artificial intelligence briefly."
    runs: int = Field(3, ge=1, le=10)
    max_new_tokens: TokenLimit = 64


class InferenceAPI:
    def __init__(self):
        self.service = InferenceService()
        self.lock = Lock()


@contextmanager
def handle_errors():
    try:
        yield
    except HTTPException:
        raise
    except (RuntimeError, OSError, ImportError, MemoryError) as exc:
        logger.exception("Inference unavailable")
        raise HTTPException(503, "Inference unavailable") from exc
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(500, "Inference failed") from exc


def get_service(request: Request):
    return request.app.state.inference.service


async def exclusive_service(request: Request):
    # Keep the reservation until the response finishes, including SSE cleanup.
    api = request.app.state.inference
    if not api.lock.acquire(blocking=False):
        raise HTTPException(409, "Inference engine is busy")
    try:
        yield api.service
    finally:
        api.lock.release()


Service = Annotated[InferenceService, Depends(get_service)]
Exclusive = Annotated[InferenceService, Depends(exclusive_service)]


def resolve_model(service, model_id):
    model_id = model_id or service.config.default_model
    if model_id not in MODEL_REGISTRY:
        raise HTTPException(404, "Unknown inference model")
    return model_id


def preflight(service, model_id):
    model_id = resolve_model(service, model_id)
    if not service.loader.validate_model(model_id)["valid"]:
        raise HTTPException(503, "Model files unavailable or invalid")

    # Reject before SSE headers or a model switch. The guarded loader rechecks
    # at load time in case GPU availability changes during the request.
    if service.config.device != "cpu":
        import torch

        if torch.cuda.is_available():
            # During a switch the old weights still occupy VRAM. Check training
            # and headroom here, then require the full budget after eviction.
            required = 512 if service.loader.loaded_model_id is not None else 4096
            availability = service.gpu_manager.check_availability(required_memory_mb=required)
            if not availability["allowed"]:
                raise HTTPException(503, detail=availability["reasons"])
        elif service.config.device == "cuda":
            raise HTTPException(503, "CUDA unavailable")
    return model_id


@router.get("/status")
def status(service: Service):
    with handle_errors():
        return service.health()


@router.get("/summary")
def summary(service: Service):
    with handle_errors():
        return service.summary()


@router.get("/models")
def models(service: Service):
    with handle_errors():
        return service.get_models()


@router.get("/runtime")
def runtime(service: Service):
    with handle_errors():
        return service.get_runtime()


@router.get("/gpu")
def gpu(service: Service):
    with handle_errors():
        return service.get_gpu()


@router.get("/cache")
def cache(
    service: Service,
    model_id: ModelId | None = None,
    sequence_length: int = Query(1024, ge=1, le=1048576),
    batch_size: int = Query(1, ge=1, le=1024),
    bytes_per_element: int = Query(2, ge=1, le=8),
):
    with handle_errors():
        return service.get_cache(
            resolve_model(service, model_id), sequence_length, batch_size, bytes_per_element
        )


@router.post("/generate")
def generate(body: GenerateRequest, service: Exclusive):
    with handle_errors():
        model_id = preflight(service, body.model_id)
        return service.generate(body.prompt, model_id, body.options())


def safe_events(events):
    try:
        yield from events
    except Exception:
        logger.exception("Inference stream failed")
        yield 'event: error\ndata: {"event":"error","message":"Inference stream failed"}\n\n'


class InferenceStream(StreamingResponse):
    def __init__(self, events):
        self.events = safe_events(events)
        super().__init__(
            self.events, media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Starlette can stop consuming between chunks on disconnect.
            # Closing the engine generator releases its runtime lock and stats.
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(self.events.close)


@router.post("/stream", response_class=StreamingResponse)
def stream(body: GenerateRequest, service: Exclusive):
    with handle_errors():
        model_id = preflight(service, body.model_id)
        return InferenceStream(service.stream(body.prompt, model_id, body.options()))


@router.post("/load")
def load(body: LoadRequest, service: Exclusive):
    with handle_errors():
        model_id = preflight(service, body.model_id)
        service.loader.load(model_id)
        return {"status": "loaded", "loaded_model": model_id}


@router.post("/unload")
def unload(service: Exclusive):
    with handle_errors():
        return service.unload()


@router.post("/benchmark")
def benchmark(body: BenchmarkRequest, service: Exclusive):
    with handle_errors():
        preflight(service, body.model_id)
        return service.run_benchmark(**body.model_dump())
