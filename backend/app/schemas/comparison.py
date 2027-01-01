"""Pydantic schemas and container for Original vs. DIP-Enhanced comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field

from app.core.config import ProcessingMode
from app.schemas.detection import DetectionConfig, DetectionResultSchema
from app.schemas.preprocessing import (
    CoordinateTransformSchema,
    ImageDimensionsSchema,
    ImageQualitySchema,
)


class ComparisonResultSchema(BaseModel):
    """Serializable comparison metrics between original and DIP-enhanced detection."""

    processing_mode: ProcessingMode
    detection_config: DetectionConfig
    controlled_same_size: bool = False
    preprocessing_resized_image: bool = False
    original_dimensions: ImageDimensionsSchema
    enhanced_dimensions: ImageDimensionsSchema
    coordinate_transform: CoordinateTransformSchema
    applied_algorithms: List[str]
    algorithm_parameters: Dict[str, Any] = Field(default_factory=dict)
    original_quality: ImageQualitySchema
    enhanced_quality: ImageQualitySchema

    original_count: int
    enhanced_count: int
    count_difference: int  # enhanced_count - original_count

    original_min_confidence: Optional[float]
    original_max_confidence: Optional[float]
    original_mean_confidence: Optional[float]
    enhanced_min_confidence: Optional[float]
    enhanced_max_confidence: Optional[float]
    enhanced_mean_confidence: Optional[float]
    mean_confidence_difference: Optional[float]  # enhanced_mean - original_mean

    dip_preprocessing_time_ms: float
    original_inference_time_ms: float
    enhanced_inference_time_ms: float
    annotation_time_ms: float
    total_processing_time_ms: float

    original_detection: DetectionResultSchema
    enhanced_detection: DetectionResultSchema
    warnings: List[str] = Field(default_factory=list)
    interpretation_note: str = (
        "Higher detected count, confidence, or classical image quality metrics "
        "do NOT guarantee higher accuracy. Evaluate against independently "
        "verified ground-truth annotations."
    )


@dataclass(frozen=True)
class ComparisonOutput:
    """In-memory output bundle for original vs. DIP-enhanced chair detection."""

    original_image: np.ndarray
    enhanced_image: np.ndarray
    original_annotated: np.ndarray
    enhanced_annotated: np.ndarray
    comparison_image: np.ndarray
    metadata: ComparisonResultSchema

    def to_metadata_dict(self) -> dict:
        return self.metadata.model_dump(mode="json")
