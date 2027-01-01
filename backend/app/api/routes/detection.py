"""Chair detection API endpoint: POST /api/v1/detect."""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, File, Form, Request, UploadFile

from app.core.config import DetectionProfile, ProcessingMode
from app.core.error_handlers import APIError
from app.core.rate_limiter import extract_client_ip
from app.schemas.api_responses import DetectAPIResponseSchema
from app.schemas.errors import ErrorResponseSchema
from app.utils.upload_utils import read_upload_bytes_safely

logger = logging.getLogger("chairvision")
router = APIRouter(prefix="/api/v1", tags=["Detection"])


def _enforce_rate_limit(request: Request) -> None:
    state = request.app.state.runtime
    direct_host = request.client.host if request.client else None
    client_ip = extract_client_ip(
        direct_host,
        request.headers.get("X-Forwarded-For"),
        trust_proxy_headers=state.settings.trust_proxy_headers,
        trusted_proxies=state.settings.trusted_proxies,
    )
    allowed, retry_after = state.rate_limiter.check_and_record(client_ip)
    if not allowed:
        raise APIError(
            "Rate limit exceeded. Please wait before submitting another processing request.",
            code="RATE_LIMIT_EXCEEDED",
            status_code=429,
            headers={"Retry-After": str(retry_after or 60)},
        )


def _check_model_ready(request: Request) -> None:
    state = request.app.state.runtime
    if not (state.ready and state.model_service.is_loaded):
        raise APIError(
            "Detection model is not ready yet.",
            code="MODEL_NOT_READY",
            status_code=503,
        )


@router.post(
    "/detect",
    response_model=DetectAPIResponseSchema,
    responses={
        400: {"model": ErrorResponseSchema},
        413: {"model": ErrorResponseSchema},
        415: {"model": ErrorResponseSchema},
        422: {"model": ErrorResponseSchema},
        429: {"model": ErrorResponseSchema},
        503: {"model": ErrorResponseSchema},
    },
    summary="Detect, count, and annotate chairs in an uploaded photograph",
)
async def detect_chairs(
    request: Request,
    image: UploadFile = File(..., description="JPEG, PNG, or WEBP classroom photograph (max 15 MB, 25 MP)."),
    profile: DetectionProfile = Form(default=DetectionProfile.AUTO, description="Detection profile: fast, balanced, high_accuracy, auto."),
    mode: ProcessingMode = Form(default=ProcessingMode.ADAPTIVE, description="DIP preprocessing mode: original, balanced, low_light, adaptive."),
    confidence: float = Form(default=0.25, ge=0.10, le=0.90, description="Minimum chair confidence score."),
    iou: float = Form(default=0.45, ge=0.10, le=0.90, description="NMS IoU threshold."),
    imgsz: Optional[int] = Form(default=None, description="Optional override (640, 960, or 1280) for fast/balanced global inference."),
    include_annotated_image: bool = Form(default=True),
    include_enhanced_image: bool = Form(default=False),
    include_original_image: bool = Form(default=False),
    include_diagnostics: bool = Form(default=False),
    output_format: str = Form(default="jpeg", description="jpeg or png."),
    output_quality: int = Form(default=85, ge=1, le=100),
) -> DetectAPIResponseSchema:
    state = request.app.state.runtime
    _enforce_rate_limit(request)
    _check_model_ready(request)

    clen = request.headers.get("Content-Length")
    if clen and clen.isdigit() and int(clen) > state.settings.max_request_body_bytes:
        raise APIError(
            "Request body exceeds maximum upload limit.",
            code="FILE_TOO_LARGE",
            status_code=413,
        )

    raw_bytes = await read_upload_bytes_safely(
        image, max_file_bytes=state.settings.max_upload_bytes
    )

    req_id = getattr(request.state, "request_id", "unknown")
    response = await state.concurrency.run(
        state.api_service.run_detect,
        raw_bytes,
        request_id=req_id,
        profile=profile,
        dip_mode=mode,
        confidence=confidence,
        iou=iou,
        imgsz=imgsz,
        include_annotated_image=include_annotated_image,
        include_enhanced_image=include_enhanced_image,
        include_original_image=include_original_image,
        include_diagnostics=include_diagnostics,
        output_format=output_format,
        output_quality=output_quality,
    )

    logger.info(
        "Detection completed",
        extra={
            "event": "detect_completed",
            "request_id": req_id,
            "endpoint": "/api/v1/detect",
            "method": "POST",
            "status_code": 200,
            "duration_ms": response.timings_ms.total,
            "profile": response.processing.requested_profile,
            "strategy": response.processing.selected_strategy,
            "device": response.processing.device,
            "upload_bytes": len(raw_bytes),
            "image_width": response.image_information.original_width,
            "image_height": response.image_information.original_height,
            "tiles_processed": response.processing.tiles_processed,
            "total_chairs": response.result.total_chairs,
        },
    )
    return response
