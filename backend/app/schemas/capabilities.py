"""Capabilities discovery schema for future Flutter mobile clients."""

from __future__ import annotations

from typing import Dict, List

from pydantic import BaseModel


class NumericRangeSchema(BaseModel):
    min: float
    max: float
    default: float


class CapabilitiesResponseSchema(BaseModel):
    app_name: str
    api_version: str
    model_name: str
    chair_class_id: int
    supported_profiles: List[str]
    profile_descriptions: Dict[str, str]
    default_profile: str
    supported_dip_modes: List[str]
    default_dip_mode: str
    supported_image_formats: List[str]
    max_upload_bytes: int
    max_upload_mb: float
    max_image_pixels: int
    confidence_range: NumericRangeSchema
    iou_range: NumericRangeSchema
    supported_inference_resolutions: List[int]
    default_inference_resolution: int
    supported_output_formats: List[str]
    default_output_format: str
    default_output_quality: int
    comparison_available: bool
    tiled_inference_available: bool
    actual_device: str
    limitations: List[str]
