"""FastAPI lifespan manager initializing shared model, services, and controls once."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Optional

from fastapi import FastAPI

from app.core.concurrency import InferenceConcurrencyManager
from app.core.config import PreprocessingConfig, ValidationConfig
from app.core.logging_config import configure_logging
from app.core.rate_limiter import InMemoryRateLimiter
from app.core.settings import APISettings, load_settings
from app.services.api_detection_service import APIDetectionService
from app.services.comparison_service import ComparisonService
from app.services.detection_service import DetectionService
from app.services.model_service import ModelService
from app.services.preprocessing_service import PreprocessingService
from app.services.profile_service import ProfileDetectionService
from app.services.tiling_service import TiledDetectionService


@dataclass
class AppRuntimeState:
    """Shared process-wide services held on ``app.state.runtime``."""

    settings: APISettings
    model_service: ModelService
    preprocessing_service: PreprocessingService
    detection_service: DetectionService
    tiling_service: TiledDetectionService
    profile_service: ProfileDetectionService
    comparison_service: ComparisonService
    api_service: APIDetectionService
    concurrency: InferenceConcurrencyManager
    rate_limiter: InMemoryRateLimiter
    ready: bool = False
    startup_error: Optional[str] = None


def build_runtime_state(
    settings: APISettings,
    *,
    model_service: Optional[ModelService] = None,
    auto_load_model: bool = True,
) -> AppRuntimeState:
    """Construct shared runtime services and optionally load + warm YOLO11n."""
    logger = configure_logging(settings.log_level)

    val_cfg = ValidationConfig(
        max_file_size_bytes=settings.max_upload_bytes,
        max_megapixels=settings.max_megapixels,
    )
    prep_cfg = PreprocessingConfig(validation=val_cfg, default_mode=settings.default_dip_mode)
    prep_svc = PreprocessingService(config=prep_cfg)

    ms = model_service or ModelService(weights_path=settings.model_path)
    det_svc = DetectionService(model_service=ms)
    tile_svc = TiledDetectionService(detection_service=det_svc)
    prof_svc = ProfileDetectionService(detection_service=det_svc, tiling_service=tile_svc)
    comp_svc = ComparisonService(preprocessing_service=prep_svc, detection_service=det_svc)
    api_svc = APIDetectionService(
        settings=settings,
        preprocessing_service=prep_svc,
        detection_service=det_svc,
        tiling_service=tile_svc,
        profile_service=prof_svc,
        comparison_service=comp_svc,
    )

    concurrency = InferenceConcurrencyManager(
        max_concurrent=settings.max_concurrent_inference,
        max_waiting=settings.max_waiting_requests,
    )
    rate_limiter = InMemoryRateLimiter(
        max_requests_per_minute=settings.rate_limit_per_minute,
        max_clients=settings.rate_limit_max_clients,
    )

    state = AppRuntimeState(
        settings=settings,
        model_service=ms,
        preprocessing_service=prep_svc,
        detection_service=det_svc,
        tiling_service=tile_svc,
        profile_service=prof_svc,
        comparison_service=comp_svc,
        api_service=api_svc,
        concurrency=concurrency,
        rate_limiter=rate_limiter,
        ready=False,
    )

    if auto_load_model:
        try:
            ms.load()
            if settings.enable_startup_warmup:
                warm_dev, cold_ms, warm_warn = ms.warmup(
                    device_preference=settings.inference_device,
                    imgsz=settings.default_imgsz,
                )
                logger.info(
                    "Model initialized and warmed up",
                    extra={
                        "event": "model_ready",
                        "device": warm_dev,
                        "duration_ms": cold_ms,
                    },
                )
                if warm_warn:
                    logger.warning(warm_warn, extra={"event": "device_fallback"})
            state.ready = True
        except Exception as exc:
            state.ready = False
            state.startup_error = "Model initialization failed."
            logger.error(
                f"Startup model initialization failed: {exc}",
                extra={"event": "model_init_failed", "error_code": "MODEL_LOAD_FAILED"},
            )
    return state


def create_lifespan(settings: Optional[APISettings] = None):
    """Create a FastAPI lifespan context manager for single-process model reuse."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg = settings or load_settings()
        logger = logging.getLogger("chairvision")
        state = build_runtime_state(cfg, auto_load_model=True)
        app.state.runtime = state
        try:
            yield
        finally:
            logger.info("Shutting down ChairVision API", extra={"event": "shutdown"})
            state.ready = False
            state.concurrency.shutdown(wait=False)

    return lifespan
