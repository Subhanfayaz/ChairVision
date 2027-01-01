"""Standalone DIP preprocessing endpoint (no YOLO inference): POST /api/v1/preprocess."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, Request, UploadFile

from app.api.routes.detection import _enforce_rate_limit
from app.core.config import ProcessingMode
from app.core.error_handlers import APIError
from app.schemas.api_responses import PreprocessAPIResponseSchema
from app.schemas.errors import ErrorResponseSchema
from app.utils.upload_utils import read_upload_bytes_safely

router = APIRouter(prefix="/api/v1", tags=["DIP Preprocessing"])


@router.post(
    "/preprocess",
    response_model=PreprocessAPIResponseSchema,
    responses={
        400: {"model": ErrorResponseSchema},
        413: {"model": ErrorResponseSchema},
        415: {"model": ErrorResponseSchema},
        422: {"model": ErrorResponseSchema},
        429: {"model": ErrorResponseSchema},
    },
    summary="Apply Phase 2 DIP preprocessing and quality analysis (no YOLO inference)",
)
async def preprocess_image(
    request: Request,
    image: UploadFile = File(..., description="JPEG, PNG, or WEBP photograph."),
    mode: ProcessingMode = Form(default=ProcessingMode.ADAPTIVE),
    include_enhanced_image: bool = Form(default=True),
    include_edge_images: bool = Form(default=False),
    include_histograms: bool = Form(default=True),
    output_format: str = Form(default="jpeg"),
    output_quality: int = Form(default=85, ge=1, le=100),
) -> PreprocessAPIResponseSchema:
    state = request.app.state.runtime
    _enforce_rate_limit(request)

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
    return await state.concurrency.run(
        state.api_service.run_preprocess,
        raw_bytes,
        request_id=req_id,
        dip_mode=mode,
        include_enhanced_image=include_enhanced_image,
        include_edge_images=include_edge_images,
        include_histograms=include_histograms,
        output_format=output_format,
        output_quality=output_quality,
    )
