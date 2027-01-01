"""Metadata-stripping JPEG/PNG encoding and Base64 payload budget guards."""

from __future__ import annotations

import base64
from typing import Tuple

import cv2
import numpy as np

from app.core.error_handlers import APIError
from app.schemas.api_responses import EncodedImageSchema
from app.utils.image_filters import resize_aspect_ratio


def normalize_output_format(fmt: str) -> Tuple[str, str, str]:
    """Normalize output format string -> ``(canonical_fmt, cv_ext, mime_type)``."""
    lowered = (fmt or "jpeg").strip().lower()
    if lowered in ("jpeg", "jpg"):
        return "jpeg", ".jpg", "image/jpeg"
    if lowered == "png":
        return "png", ".png", "image/png"
    raise APIError(
        "Unsupported output_format. Allowed values: 'jpeg' or 'png'.",
        code="INVALID_CONFIGURATION",
        status_code=422,
    )


def encode_image_to_base64(
    image: np.ndarray,
    *,
    output_format: str = "jpeg",
    quality: int = 85,
    max_dimension: int = 1600,
    max_bytes: int = 8 * 1024 * 1024,
) -> EncodedImageSchema:
    """Resize output (never affecting inference), encode cleanly without EXIF, and Base64-wrap."""
    if image is None or image.size == 0:
        raise APIError(
            "Unable to encode empty output image.",
            code="PROCESSING_FAILED",
            status_code=500,
        )

    canonical_fmt, ext, mime_type = normalize_output_format(output_format)
    if not (1 <= quality <= 100):
        raise APIError(
            "output_quality must be between 1 and 100.",
            code="INVALID_CONFIGURATION",
            status_code=422,
        )

    work = image
    if max_dimension > 0 and max(work.shape[:2]) > max_dimension:
        work = resize_aspect_ratio(work, max_dimension=max_dimension).image

    # OpenCV imencode produces clean JPEG/PNG buffers with NO EXIF/metadata attached.
    params = (
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        if canonical_fmt == "jpeg"
        else [int(cv2.IMWRITE_PNG_COMPRESSION), 6]
    )
    ok, encoded_buf = cv2.imencode(ext, work, params)
    if not ok:
        raise APIError(
            "Failed to encode output visualization image.",
            code="PROCESSING_FAILED",
            status_code=500,
        )

    raw_bytes = encoded_buf.tobytes()
    if len(raw_bytes) > max_bytes:
        raise APIError(
            "Encoded output image exceeds the response size budget. "
            "Reduce output_quality, use 'jpeg', or disable image outputs.",
            code="RESPONSE_TOO_LARGE",
            status_code=413,
        )

    b64_str = base64.b64encode(raw_bytes).decode("ascii")
    h, w = work.shape[:2]
    return EncodedImageSchema(
        mime_type=mime_type,
        encoding="base64",
        width=int(w),
        height=int(h),
        byte_size=len(raw_bytes),
        data=b64_str,
    )
