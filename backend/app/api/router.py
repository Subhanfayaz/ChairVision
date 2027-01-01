"""Central router aggregating all ChairVision API endpoint groups."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.routes import capabilities, comparison, detection, health, preprocessing

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(capabilities.router)
api_router.include_router(detection.router)
api_router.include_router(comparison.router)
api_router.include_router(preprocessing.router)
