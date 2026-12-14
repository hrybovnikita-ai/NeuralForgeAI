from __future__ import annotations

import json
import logging
from threading import Lock
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ai_engine.provider_gateway import (
    ProviderConfigurationError,
    ProviderGateway,
    ProviderName,
    ProviderRequestError,
)
router = APIRouter(prefix="/api/ai", tags=["Text Generation"])


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["gemini", "openai", "local"] = "gemini"
    model: str = Field(min_length=1, max_length=128)
    prompt: str = Field(min_length=1, max_length=100_000)
    max_tokens: int = Field(default=4096, ge=1, le=8192)
    use_rag: bool = False


class RagIndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    documents: list[dict[str, Any]] = Field(min_length=1, max_length=500)


class RagAskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=100_000)
    provider: Literal["gemini", "openai", "local"] = "local"
    model: str = Field(min_length=1, max_length=128)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    top_k: int = Field(default=3, ge=1, le=10)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=10)


_rag_lock = Lock()


def _rag(request: Request):
    from ai_engine.rag.service import RAGService

    with _rag_lock:
        service = getattr(request.app.state, "rag_service", None)
        if service is None:
            service = RAGService()
            request.app.state.rag_service = service
        return service


def _prepare(request, payload):
    if not payload.use_rag:
        return payload.prompt, []
    service = _rag(request)
    if not hasattr(service, "prepare"):
        return service.augment_prompt(payload.prompt), []
    prompt, sources, _ = service.prepare(payload.prompt)
    return prompt, sources


@router.post("/rag/upload")
def upload_document(request: Request, file: UploadFile):
    from ai_engine.rag.ingestion import MAX_BYTES

    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Upload limit is 10 MiB.")
    try:
        service = _rag(request)
        added = service.engine.upload(file.filename or "", data)
        return {"indexed": added, "total": len(service.engine.documents())}
    except ValueError as exc:
        raise _handle_error(exc) from exc


@router.delete("/rag/documents/{document_id}")
def delete_document(document_id: int, request: Request):
    if not _rag(request).engine.delete(document_id):
        raise HTTPException(404, "Source no longer exists.")
    return {"deleted": document_id}


@router.post("/rag/search")
def search_documents(payload: SearchRequest, request: Request):
    try:
        return _rag(request).ask(payload.query, top_k=payload.top_k)
    except ValueError as exc:
        raise _handle_error(exc) from exc


def _handle_error(error: Exception) -> HTTPException:
    if isinstance(error, ProviderConfigurationError):
        return HTTPException(status_code=503, detail=str(error))
    if isinstance(error, ProviderRequestError):
        return HTTPException(status_code=502, detail=str(error))
    if isinstance(error, ValueError):
        return HTTPException(status_code=422, detail=str(error))
    raise error


@router.get("/providers")
def providers(request: Request) -> list[dict[str, object]]:
    return request.app.state.provider_gateway.providers()


@router.get("/providers/{provider}/models")
def models(provider: ProviderName, request: Request) -> list[str]:
    try:
        return request.app.state.provider_gateway.list_models(provider)
    except (ProviderConfigurationError, ProviderRequestError, ValueError) as error:
        raise _handle_error(error) from error


@router.get("/usage")
def usage(request: Request) -> dict[str, dict[str, int]]:
    return request.app.state.provider_gateway.usage.snapshot()


@router.get("/rag/status")
def rag_status(request: Request) -> dict[str, object]:
    try:
        return _rag(request).status()
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.post("/rag/index")
def rag_index(payload: RagIndexRequest, request: Request) -> dict[str, object]:
    try:
        return _rag(request).index_documents(payload.documents)
    except ValueError as exc:
        raise _handle_error(exc) from exc


@router.post("/rag/ask")
def rag_ask(payload: RagAskRequest, request: Request) -> dict[str, object]:
    gateway: ProviderGateway = request.app.state.provider_gateway

    def generator(prompt: str) -> str:
        result = gateway.generate(
            payload.provider, payload.model, prompt, payload.max_tokens
        )
        return str(result["response"])

    try:
        answer = _rag(request).ask(
            payload.query,
            generator=generator,
            top_k=payload.top_k,
        )
    except (ProviderConfigurationError, ProviderRequestError, ValueError) as error:
        raise _handle_error(error) from error
    return answer


@router.post("/generate")
def generate(payload: GenerationRequest, request: Request) -> dict[str, object]:
    try:
        prompt, sources = _prepare(request, payload)
        result = request.app.state.provider_gateway.generate(
            payload.provider, payload.model, prompt, payload.max_tokens
        )
        return {**result, "sources": sources} if payload.use_rag else result
    except (ProviderConfigurationError, ProviderRequestError, ValueError) as error:
        raise _handle_error(error) from error


@router.post("/stream")
def stream(payload: GenerationRequest, request: Request) -> StreamingResponse:
    gateway: ProviderGateway = request.app.state.provider_gateway

    def events():
        try:
            prompt, sources = _prepare(request, payload)
            if payload.use_rag:
                yield "data: " + json.dumps({"type": "sources", "sources": sources}) + "\n\n"
            for event in gateway.stream(
                payload.provider, payload.model, prompt, payload.max_tokens
            ):
                yield f"data: {json.dumps(event, ensure_ascii=True)}\n\n"
            yield "event: done\ndata: {}\n\n"
        except (ProviderConfigurationError, ProviderRequestError, ValueError) as error:
            response = _handle_error(error)
            yield (
                "event: error\ndata: "
                + json.dumps(
                    {"status": response.status_code, "detail": response.detail},
                    ensure_ascii=True,
                )
                + "\n\n"
            )
        except Exception:
            logging.getLogger(__name__).exception("Generation stream failed")
            yield 'event: error\ndata: {"status":500,"detail":"Text generation failed; see server logs."}\n\n'

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
