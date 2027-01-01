"""Request ID, structured access logging, and safe security header middleware."""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

logger = logging.getLogger("chairvision")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attaches unique X-Request-ID, security headers, and structured access logs."""

    async def dispatch(self, request: Request, call_next) -> Response:
        req_id = uuid.uuid4().hex
        request.state.request_id = req_id
        t0 = time.perf_counter()

        response = await call_next(request)

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"

        logger.info(
            "HTTP request completed",
            extra={
                "event": "http_request",
                "request_id": req_id,
                "endpoint": request.url.path,
                "method": request.method,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response
