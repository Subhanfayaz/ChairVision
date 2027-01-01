"""Standardized error response schemas for ChairVision API."""

from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel


class ErrorDetailSchema(BaseModel):
    """Structured error body returned across all non-2xx responses."""

    code: str
    message: str
    details: Optional[Dict[str, Any]] = None


class ErrorResponseSchema(BaseModel):
    """Top-level error envelope."""

    success: bool = False
    request_id: str
    error: ErrorDetailSchema
