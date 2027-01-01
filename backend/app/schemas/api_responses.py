"""Strongly typed mobile-friendly API response schemas for detect/compare/preprocess."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.schemas.preprocessing import HistogramPairSchema, ImageQualitySchema


class EncodedImageSchema(BaseModel):
    """Base64-encoded visualization image payload with MIME and size metadata."""

    mime_type: str
    encoding: str = "base64"
    width: int
    height: int
    byte_size: int
    data: str


class BBoxXYXYSchema(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    height: float
    center_x: float
    center_y: float


class NormalizedBBoxOutSchema(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    height: float
    center_x: float
    center_y: float


class APIDetectionItemSchema(BaseModel):
    id: str
    chair_number: int
    class_id: int
    class_name: str
    confidence: float
    bbox: BBoxXYXYSchema
    normalized_bbox: NormalizedBBoxOutSchema


class ConfidenceStatsSchema(BaseModel):
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    mean: Optional[float] = None


class DetectionResultBlockSchema(BaseModel):
    total_chairs: int
    detections: List[APIDetectionItemSchema] = Field(default_factory=list)
    confidence_statistics: ConfidenceStatsSchema


class DetectionProcessingInfoSchema(BaseModel):
    requested_profile: str
    selected_strategy: str
    inference_resolution: int
    tiled_inference: bool
    tiles_processed: int
    selection_reason: str
    dip_mode: str
    applied_algorithms: List[str]
    device: str
    pre_fusion_count: Optional[int] = None
    suppressed_duplicates_count: Optional[int] = None


class ImageInformationSchema(BaseModel):
    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    exif_orientation: int = 1
    annotated_includes_banner: bool = True
    coordinate_reference: str = "original_normalized_image"


class DetectionTimingsSchema(BaseModel):
    validation: float
    preprocessing: float
    inference: float
    fusion: float
    annotation: float
    encoding: float
    total: float


class DetectionImagesSchema(BaseModel):
    annotated: Optional[EncodedImageSchema] = None
    enhanced: Optional[EncodedImageSchema] = None
    original: Optional[EncodedImageSchema] = None
    diagnostic_tiles: Optional[EncodedImageSchema] = None
    diagnostic_fusion: Optional[EncodedImageSchema] = None


class DetectAPIResponseSchema(BaseModel):
    success: bool = True
    request_id: str
    api_version: str = "v1"
    result: DetectionResultBlockSchema
    processing: DetectionProcessingInfoSchema
    image_information: ImageInformationSchema
    quality: ImageQualitySchema
    timings_ms: DetectionTimingsSchema
    images: DetectionImagesSchema
    warnings: List[str] = Field(default_factory=list)


class CompareImagesSchema(BaseModel):
    original_annotated: Optional[EncodedImageSchema] = None
    enhanced_annotated: Optional[EncodedImageSchema] = None
    side_by_side: Optional[EncodedImageSchema] = None


class CompareAPIResponseSchema(BaseModel):
    success: bool = True
    request_id: str
    api_version: str = "v1"
    locked_strategy: str
    controlled_same_size: bool
    inference_resolution: int
    tiled_inference: bool
    tiles_processed: int
    dip_mode: str
    applied_algorithms: List[str]
    original_count: int
    enhanced_count: int
    count_difference: int
    original_confidence_statistics: ConfidenceStatsSchema
    enhanced_confidence_statistics: ConfidenceStatsSchema
    mean_confidence_difference: Optional[float]
    original_result: DetectionResultBlockSchema
    enhanced_result: DetectionResultBlockSchema
    original_quality: ImageQualitySchema
    enhanced_quality: ImageQualitySchema
    image_information: ImageInformationSchema
    timings_ms: Dict[str, float]
    images: CompareImagesSchema
    warnings: List[str] = Field(default_factory=list)
    note: str = (
        "Count and confidence differences are NOT accuracy metrics. "
        "Independently verified ground truth is required to determine accuracy."
    )


class PreprocessImagesSchema(BaseModel):
    enhanced: Optional[EncodedImageSchema] = None
    grayscale: Optional[EncodedImageSchema] = None
    canny_edges: Optional[EncodedImageSchema] = None
    morphological_edges: Optional[EncodedImageSchema] = None


class PreprocessAPIResponseSchema(BaseModel):
    success: bool = True
    request_id: str
    api_version: str = "v1"
    dip_mode: str
    applied_algorithms: List[str]
    algorithm_parameters: Dict[str, Any]
    image_information: ImageInformationSchema
    original_quality: ImageQualitySchema
    enhanced_quality: ImageQualitySchema
    histograms: Optional[Dict[str, HistogramPairSchema]] = None
    timings_ms: Dict[str, float]
    total_processing_time_ms: float
    images: PreprocessImagesSchema
    warnings: List[str] = Field(default_factory=list)
