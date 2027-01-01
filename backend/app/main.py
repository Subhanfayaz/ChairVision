"""FastAPI application entrypoint for ChairVision."""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api.router import api_router
from app.core.error_handlers import register_error_handlers
from app.core.lifespan import AppRuntimeState, create_lifespan
from app.core.middleware import RequestContextMiddleware
from app.core.settings import APISettings, load_settings

_DESCRIPTION = """
**ChairVision API** detects and counts classroom chairs using traditional
**Digital Image Processing (DIP)** preprocessing combined with **Ultralytics YOLO11n**
(COCO class `56` — `chair`).

### Key Notes
- **Supported upload formats:** `JPEG`, `PNG`, `WEBP` (max **15 MB**, **25 MP**).
- **iPhone compatibility:** Convert `HEIC`/`HEIF` and `MPO` photos to JPEG before uploading.
- **Coordinate contract:** Every `bbox` and `normalized_bbox` refers to the **EXIF-normalized original photograph**, never the appended header banner on annotated images.
- **Detection profiles:** `fast` (640 global), `balanced` (960 global), `high_accuracy` (fused global+tiled on large images), `auto` (bounded escalation).
- **Stateless:** No database and no permanent storage of uploaded photographs.
"""


def create_app(
    settings: Optional[APISettings] = None,
    *,
    runtime_state: Optional[AppRuntimeState] = None,
) -> FastAPI:
    """Create and configure the ChairVision FastAPI app instance."""
    cfg = settings or load_settings()
    lifespan = None if runtime_state is not None else create_lifespan(cfg)

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=_DESCRIPTION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    if runtime_state is not None:
        app.state.runtime = runtime_state

    # Security middleware (explicit CORS origins, no wildcard+credentials).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "X-Request-ID"],
    )
    if cfg.trusted_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(cfg.trusted_hosts))
    app.add_middleware(RequestContextMiddleware)

    register_error_handlers(app)
    app.include_router(api_router)
    return app


# Module-level ASGI app for `uvicorn app.main:app`
app = create_app()
