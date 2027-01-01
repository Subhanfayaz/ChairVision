"""Structured JSON logging configuration suitable for local dev and Railway."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any, Dict

_STANDARD_FIELDS = {
    "request_id",
    "endpoint",
    "method",
    "status_code",
    "duration_ms",
    "profile",
    "strategy",
    "device",
    "upload_bytes",
    "image_width",
    "image_height",
    "tiles_processed",
    "total_chairs",
    "error_code",
    "event",
}


class JSONLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON without image bytes or secrets."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in _STANDARD_FIELDS:
            if hasattr(record, key):
                val = getattr(record, key)
                if val is not None:
                    payload[key] = val
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure root ChairVision JSON logger idempotently."""
    logger = logging.getLogger("chairvision")
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JSONLogFormatter())
        logger.addHandler(handler)
    else:
        for h in logger.handlers:
            h.setLevel(numeric_level)
    return logger
