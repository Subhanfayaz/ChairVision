"""Pydantic schemas and containers for ChairVision YOLO11 chair detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field, field_validator

from app.core.config import (
    ALLOWED_IMAGE_SIZES,
    DetectionDefaults,
    DetectionProfile,
    DetectionStrategy,
    DevicePreference,
    ProcessingMode,
)
from app.schemas.preprocessing import CoordinateTransformSchema, ImageDimensionsSchema

_DEFAULTS = DetectionDefaults()


class DetectionConfig(BaseModel):
    """Validated configuration for YOLO11n chair detection."""

    model_name: str = "yolo11n"
    confidence_threshold: float = Field(
        default=_DEFAULTS.confidence_default,
        ge=_DEFAULTS.confidence_min,
        le=_DEFAULTS.confidence_max,
    )
    iou_threshold: float = Field(
        default=_DEFAULTS.iou_default,
        ge=_DEFAULTS.iou_min,
        le=_DEFAULTS.iou_max,
    )
    imgsz: int = Field(default=_DEFAULTS.imgsz_default)
    max_det: int = Field(
        default=_DEFAULTS.max_det_default,
        ge=_DEFAULTS.max_det_min,
        le=_DEFAULTS.max_det_max,
    )
    device: DevicePreference = _DEFAULTS.device_default
    processing_mode: ProcessingMode = _DEFAULTS.processing_mode_default

    @field_validator("imgsz")
    @classmethod
    def validate_imgsz(cls, value: int) -> int:
        if value not in ALLOWED_IMAGE_SIZES:
            allowed = ", ".join(str(s) for s in ALLOWED_IMAGE_SIZES)
            raise ValueError(f"Unsupported inference imgsz={value}. Allowed: {allowed}.")
        return value


class NormalizedBBoxSchema(BaseModel):
    """Bounding box normalized to [0, 1] relative to image dimensions."""

    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    height: float
    center_x: float
    center_y: float


class ChairDetectionSchema(BaseModel):
    """Structured metadata for a single accepted chair detection."""

    chair_id: str
    chair_number: int
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    height: float
    center_x: float
    center_y: float
    normalized_bbox: NormalizedBBoxSchema


class DetectionResultSchema(BaseModel):
    """Serializable detection result returned by DetectionService."""

    total_chairs: int
    min_confidence: Optional[float]
    max_confidence: Optional[float]
    mean_confidence: Optional[float]
    detections: List[ChairDetectionSchema] = Field(default_factory=list)
    inference_device: str
    requested_device: DevicePreference
    detection_config: DetectionConfig
    image_dimensions: ImageDimensionsSchema
    inference_time_ms: float
    rejected_invalid_detections: int = 0
    max_det_reached: bool = False
    warnings: List[str] = Field(default_factory=list)
    coordinate_transform: Optional[CoordinateTransformSchema] = None
    # Phase 4 backward-compatible profile/tiling metadata (optional)
    requested_profile: Optional[DetectionProfile] = None
    selected_strategy: DetectionStrategy = DetectionStrategy.GLOBAL
    tiled_used: bool = False
    tiles_processed: int = 0
    selection_reason: Optional[str] = None
    total_processing_time_ms: Optional[float] = None
    pre_fusion_count: Optional[int] = None
    suppressed_duplicates_count: Optional[int] = None


@dataclass(frozen=True)
class DetectionOutput:
    """In-memory detection output pairing annotated BGR image with schema metadata."""

    image_bgr: np.ndarray
    annotated_image: np.ndarray
    metadata: DetectionResultSchema
    annotation_time_ms: float

    def to_metadata_dict(self) -> dict:
        return self.metadata.model_dump(mode="json")

    @property
    def total_chairs(self) -> int:
        return self.metadata.total_chairs

    def get_boxes_xyxy(self) -> List[Tuple[float, float, float, float]]:
        return [(d.x1, d.y1, d.x2, d.y2) for d in self.metadata.detections]
