"""Pydantic schemas and container models for ChairVision preprocessing results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
from pydantic import BaseModel, Field

from app.core.config import ProcessingMode


class ImageDimensionsSchema(BaseModel):
    """Width and height pair in pixels."""

    width: int
    height: int


class CoordinateTransformSchema(BaseModel):
    """Forward and inverse scale metadata between original and processed images.

    Future detection bounding boxes predicted on ``processed`` coordinates can
    be mapped back to the EXIF-normalized ``original`` image using
    ``map_bbox_to_original``.
    """

    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    scale_x: float
    scale_y: float
    inverse_scale_x: float
    inverse_scale_y: float
    exif_orientation: int = 1
    exif_transposed: bool = False
    resized: bool = False

    def map_point_to_original(self, x: float, y: float) -> Tuple[float, float]:
        """Map a point from processed image space to original normalized space."""
        ox = min(max(x * self.inverse_scale_x, 0.0), float(self.original_width))
        oy = min(max(y * self.inverse_scale_y, 0.0), float(self.original_height))
        return ox, oy

    def map_bbox_to_original(
        self, x1: float, y1: float, x2: float, y2: float
    ) -> Tuple[float, float, float, float]:
        """Map an (x1, y1, x2, y2) bounding box back to original normalized space."""
        ox1, oy1 = self.map_point_to_original(x1, y1)
        ox2, oy2 = self.map_point_to_original(x2, y2)
        return ox1, oy1, ox2, oy2

    def map_bbox_to_processed(
        self, x1: float, y1: float, x2: float, y2: float
    ) -> Tuple[float, float, float, float]:
        """Map an (x1, y1, x2, y2) bounding box into processed image space."""
        px1 = min(max(x1 * self.scale_x, 0.0), float(self.processed_width))
        py1 = min(max(y1 * self.scale_y, 0.0), float(self.processed_height))
        px2 = min(max(x2 * self.scale_x, 0.0), float(self.processed_width))
        py2 = min(max(y2 * self.scale_y, 0.0), float(self.processed_height))
        return px1, py1, px2, py2


class ImageQualitySchema(BaseModel):
    """Serializable representation of heuristic image quality metrics."""

    width: int
    height: int
    megapixels: float
    mean_luminance: float
    brightness_class: str
    clipped_dark_ratio: float
    clipped_bright_ratio: float
    exposure_class: str
    contrast_std: float
    contrast_class: str
    sharpness_laplacian_var: float
    sharpness_class: str
    noise_sigma: float
    noise_sigma_mad: float
    impulse_noise_ratio: float
    noise_class: str
    recommendations: List[str] = Field(default_factory=list)


class HistogramSchema(BaseModel):
    """Serializable histogram data for a single 8-bit channel."""

    channel: str
    bins: int
    total_pixels: int
    counts: List[int]
    normalized: List[float]
    mean: float
    std: float
    median: float
    p05: float
    p95: float


class HistogramPairSchema(BaseModel):
    """BT.601 grayscale and CIELAB L-channel luminance histograms."""

    grayscale: HistogramSchema
    lab_luminance: HistogramSchema


class PreprocessingMetadata(BaseModel):
    """Complete JSON-serializable metadata emitted by the preprocessing pipeline."""

    image_format: str
    source_mode: str
    file_size_bytes: int
    selected_mode: ProcessingMode
    applied_algorithms: List[str]
    algorithm_parameters: Dict[str, Any]
    original_dimensions: ImageDimensionsSchema
    processed_dimensions: ImageDimensionsSchema
    coordinate_transform: CoordinateTransformSchema
    original_quality: ImageQualitySchema
    enhanced_quality: ImageQualitySchema
    original_histograms: HistogramPairSchema
    enhanced_histograms: HistogramPairSchema
    algorithm_timings_ms: Dict[str, float]
    total_processing_time_ms: float
    warnings: List[str] = Field(default_factory=list)


@dataclass(frozen=True)
class PreprocessingResult:
    """Unified output object returned by ``PreprocessingService``.

    NOTE: ``enhanced_image`` (3-channel BGR) is intended as the primary input
    for future YOLO11n inference. ``grayscale_image``, ``canny_edge_map``, and
    ``morphological_edge_map`` are strictly analysis/visualization outputs.
    """

    original_image: np.ndarray
    enhanced_image: np.ndarray
    grayscale_image: np.ndarray
    canny_edge_map: np.ndarray
    morphological_edge_map: np.ndarray
    metadata: PreprocessingMetadata

    def to_metadata_dict(self, include_histograms: bool = True) -> Dict[str, Any]:
        """Export metadata as a plain JSON-serializable dictionary."""
        data = self.metadata.model_dump(mode="json")
        if not include_histograms:
            data.pop("original_histograms", None)
            data.pop("enhanced_histograms", None)
        return data
