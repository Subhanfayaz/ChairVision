"""Centralized JSON error handlers preventing stack trace or path leaks."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.concurrency import ServerBusyError
from app.core.exceptions import (
    ChairVisionError,
    CorruptedImageError,
    DetectionError,
    EmptyImageError,
    ImageDimensionsError,
    ImageTooLargeError,
    ModelLoadError,
    PreprocessingError,
    UnsupportedImageFormatError,
)

logger = logging.getLogger("chairvision")


class APIError(ChairVisionError):
    """Typed HTTP-aware API exception with safe client message."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        status_code: int,
        details: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(message, code=code)
        self.status_code = status_code
        self.details = details
        self.headers = headers or {}


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or uuid.uuid4().hex


def build_error_response(
    request: Request,
    *,
    code: str,
    message: str,
    status_code: int,
    details: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
) -> JSONResponse:
    req_id = _request_id(request)
    body = {
        "success": False,
        "request_id": req_id,
        "error": {
            "code": code,
            "message": message,
            "details": details,
        },
    }
    resp_headers = {"X-Request-ID": req_id}
    if headers:
        resp_headers.update(headers)
    return JSONResponse(status_code=status_code, content=body, headers=resp_headers)


_DOMAIN_ERROR_MAP = [
    (EmptyImageError, 400, "EMPTY_FILE", "The uploaded file is empty."),
    (ImageTooLargeError, 413, "FILE_TOO_LARGE", "The uploaded file exceeds the maximum allowed size."),
    (UnsupportedImageFormatError, 415, "UNSUPPORTED_IMAGE_FORMAT", "Unsupported image format. Upload JPEG, PNG, or WEBP."),
    (ImageDimensionsError, 400, "IMAGE_TOO_LARGE", "Image dimensions exceed allowed limits or are invalid."),
    (CorruptedImageError, 400, "INVALID_IMAGE", "The uploaded file is not a valid or readable image."),
    (ModelLoadError, 503, "MODEL_NOT_READY", "Detection model is unavailable or failed to initialize."),
    (DetectionError, 500, "DETECTION_FAILED", "Chair detection could not be completed."),
    (PreprocessingError, 400, "PROCESSING_FAILED", "Image preprocessing failed."),
]


def register_error_handlers(app: FastAPI) -> None:
    """Register safe, uniform JSON exception handlers on the FastAPI app."""

    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
        logger.warning(
            "API error",
            extra={
                "event": "api_error",
                "request_id": _request_id(request),
                "endpoint": request.url.path,
                "method": request.method,
                "status_code": exc.status_code,
                "error_code": exc.code,
            },
        )
        return build_error_response(
            request,
            code=exc.code,
            message=exc.message,
            status_code=exc.status_code,
            details=exc.details,
            headers=exc.headers,
        )

    @app.exception_handler(ServerBusyError)
    async def server_busy_handler(request: Request, exc: ServerBusyError) -> JSONResponse:
        return build_error_response(
            request,
            code="SERVER_BUSY",
            message="The inference server is currently busy. Please retry shortly.",
            status_code=503,
            headers={"Retry-After": str(exc.retry_after_seconds)},
        )

    @app.exception_handler(ChairVisionError)
    async def domain_error_handler(request: Request, exc: ChairVisionError) -> JSONResponse:
        for cls, status, code, safe_msg in _DOMAIN_ERROR_MAP:
            if isinstance(exc, cls):
                # Keep validation guidance safe while stripping filesystem paths.
                logger.warning(
                    "Domain error",
                    extra={
                        "event": "domain_error",
                        "request_id": _request_id(request),
                        "endpoint": request.url.path,
                        "method": request.method,
                        "status_code": status,
                        "error_code": code,
                    },
                )
                return build_error_response(
                    request, code=code, message=safe_msg, status_code=status
                )
        return build_error_response(
            request,
            code="PROCESSING_FAILED",
            message="Processing failed due to an unexpected error.",
            status_code=500,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Expose concise field names/reasons without leaking internal objects.
        fields = [
            {
                "field": ".".join(str(p) for p in err.get("loc", [])),
                "message": str(err.get("msg", "Invalid value.")),
            }
            for err in exc.errors()[:10]
        ]
        return build_error_response(
            request,
            code="INVALID_CONFIGURATION",
            message="Request parameters or form fields are invalid.",
            status_code=422,
            details={"fields": fields},
        )

    @app.exception_handler(StarletteHTTPException)
    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code_map = {
            400: "INVALID_IMAGE",
            404: "NOT_FOUND",
            405: "METHOD_NOT_ALLOWED",
            413: "FILE_TOO_LARGE",
            415: "UNSUPPORTED_IMAGE_FORMAT",
            429: "RATE_LIMIT_EXCEEDED",
            503: "MODEL_NOT_READY",
        }
        code = code_map.get(exc.status_code, "HTTP_ERROR")
        msg = exc.detail if isinstance(exc.detail, str) else "Request failed."
        return build_error_response(
            request, code=code, message=msg, status_code=exc.status_code
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "Unhandled server exception",
            extra={
                "event": "unhandled_exception",
                "request_id": _request_id(request),
                "endpoint": request.url.path,
                "method": request.method,
                "status_code": 500,
                "error_code": "INTERNAL_SERVER_ERROR",
            },
        )
        return build_error_response(
            request,
            code="INTERNAL_SERVER_ERROR",
            message="An internal server error occurred.",
            status_code=500,
        )
