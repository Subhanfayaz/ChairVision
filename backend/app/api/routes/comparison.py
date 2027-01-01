"""Original vs. DIP-Enhanced comparison endpoint: POST /api/v1/compare."""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, Form, Request, UploadFile

from app.api.routes.detection import _check_model_ready, _enforce_rate_limit
from app.core.config import DetectionProfile, ProcessingMode
from app.core.error_handlers import APIError
from app.schemas.api_responses import CompareAPIResponseSchema
from app.schemas.errors import ErrorResponseSchema
from app.utils.upload_utils import read_upload_bytes_safely

logger = logging.getLogger("chairvision")
router = APIRouter(prefix="/api/v1", tags=["Comparison"])


@router.post(
    "/compare",
    response_model=CompareAPIResponseSchema,
    responses={
        400: {"model": ErrorResponseSchema},
        413: {"model": ErrorResponseSchema},
        415: {"model": ErrorResponseSchema},
        422: {"model": ErrorResponseSchema},
        429: {"model": ErrorResponseSchema},
        503: {"model": ErrorResponseSchema},
    },
    summary="Compare original vs. DIP-enhanced detection with a locked strategy",
)
async def compare_detections(
    request: Request,
    image: UploadFile = File(..., description="JPEG, PNG, or WEBP classroom photograph."),
    profile: DetectionProfile = Form(default=DetectionProfile.AUTO),
    mode: ProcessingMode = Form(default=ProcessingMode.ADAPTIVE),
    confidence: float = Form(default=0.25, ge=0.10, le=0.90),
    iou: float = Form(default=0.45, ge=0.10, le=0.90),
    same_size: bool = Form(default=True, description="Resize both inputs identically to isolate enhancement from resizing."),
    include_images: bool = Form(default=True),
    output_format: str = Form(default="jpeg"),
    output_quality: int = Form(default=85, ge=1, le=100),
) -> CompareAPIResponseSchema:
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
        state.api_service.run_compare,
        raw_bytes,
        request_id=req_id,
        profile=profile,
        dip_mode=mode,
        confidence=confidence,
        iou=iou,
        same_size=same_size,
        include_images=include_images,
        output_format=output_format,
        output_quality=output_quality,
    )

    logger.info(
        "Comparison completed",
        extra={
            "event": "compare_completed",
            "request_id": req_id,
            "endpoint": "/api/v1/compare",
            "method": "POST",
            "status_code": 200,
            "duration_ms": response.timings_ms.get("total"),
            "profile": profile.value,
            "strategy": response.locked_strategy,
            "upload_bytes": len(raw_bytes),
            "tiles_processed": response.tiles_processed,
            "total_chairs": response.enhanced_count,
        },
    )
    return response
