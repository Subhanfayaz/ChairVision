"""Health, liveness, readiness, and root info response schemas."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class RootInfoSchema(BaseModel):
    name: str
    version: str
    status: str
    documentation: str
    health: str
    api_version: str


class LiveHealthSchema(BaseModel):
    status: str
    alive: bool


class ReadyHealthSchema(BaseModel):
    status: str
    ready: bool
    model_loaded: bool


class ModelHealthSchema(BaseModel):
    name: str
    loaded: bool
    chair_class_id: Optional[int]
    device: Optional[str]


class HealthResponseSchema(BaseModel):
    status: str
    ready: bool
    model: ModelHealthSchema
    api_version: str
