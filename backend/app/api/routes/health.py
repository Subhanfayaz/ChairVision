"""Root, health, liveness, and readiness routes (exempt from rate limits)."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.schemas.health import (
    HealthResponseSchema,
    LiveHealthSchema,
    ModelHealthSchema,
    ReadyHealthSchema,
    RootInfoSchema,
)

router = APIRouter(tags=["Health & Service Info"])


@router.get("/", response_model=RootInfoSchema, summary="Service overview")
async def root(request: Request) -> RootInfoSchema:
    state = request.app.state.runtime
    return RootInfoSchema(
        name=state.settings.app_name,
        version=state.settings.app_version,
        status="running",
        documentation="/docs",
        health="/health",
        api_version=state.settings.api_version,
    )


@router.get("/health/live", response_model=LiveHealthSchema, summary="Liveness probe")
async def health_live() -> LiveHealthSchema:
    return LiveHealthSchema(status="alive", alive=True)


@router.get("/health/ready", response_model=ReadyHealthSchema, summary="Readiness probe")
async def health_ready(request: Request):
    state = request.app.state.runtime
    loaded = state.model_service.is_loaded
    is_ready = bool(state.ready and loaded)
    payload = ReadyHealthSchema(
        status="ready" if is_ready else "not_ready",
        ready=is_ready,
        model_loaded=loaded,
    )
    if not is_ready:
        return JSONResponse(status_code=503, content=payload.model_dump())
    return payload


@router.get("/health", response_model=HealthResponseSchema, summary="Service health summary")
async def health(request: Request) -> HealthResponseSchema:
    state = request.app.state.runtime
    ms = state.model_service
    is_ready = bool(state.ready and ms.is_loaded)
    device, _ = ms.resolve_device(state.settings.inference_device)
    return HealthResponseSchema(
        status="healthy" if is_ready else "degraded",
        ready=is_ready,
        model=ModelHealthSchema(
            name="YOLO11n",
            loaded=ms.is_loaded,
            chair_class_id=ms.chair_class_id if ms.is_loaded else None,
            device=ms.active_device or device,
        ),
        api_version=state.settings.api_version,
    )
