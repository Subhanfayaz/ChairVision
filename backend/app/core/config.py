"""Configuration dataclasses and enums for the ChairVision DIP pipeline.

All thresholds and algorithm parameters are centralized here instead of being
hardcoded inside processing functions.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Tuple

# Portable repository/backend path resolution (independent of working directory)
BACKEND_DIR: Path = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS_PATH: Path = Path(
    os.getenv("CHAIRVISION_WEIGHTS_PATH", str(BACKEND_DIR / "weights" / "yolo11n.pt"))
)


class ProcessingMode(str, Enum):
    """Supported preprocessing modes."""

    ORIGINAL = "original"
    BALANCED = "balanced"
    LOW_LIGHT = "low_light"
    ADAPTIVE = "adaptive"


class DevicePreference(str, Enum):
    """Supported inference device selection preferences."""

    AUTO = "auto"
    CPU = "cpu"
    MPS = "mps"


class DetectionProfile(str, Enum):
    """High-level user-facing detection profiles."""

    FAST = "fast"
    BALANCED = "balanced"
    HIGH_ACCURACY = "high_accuracy"
    AUTO = "auto"


class DetectionStrategy(str, Enum):
    """Underlying inference execution strategies."""

    GLOBAL = "global"
    TILED = "tiled"
    FUSED = "fused"


ALLOWED_IMAGE_SIZES: Tuple[int, ...] = (640, 960, 1280)


@dataclass(frozen=True)
class ValidationConfig:
    """Limits and normalization settings for safe image decoding."""

    allowed_formats: Tuple[str, ...] = ("JPEG", "PNG", "WEBP")
    max_file_size_bytes: int = 15 * 1024 * 1024  # 15 MB
    max_megapixels: float = 25.0
    min_dimension: int = 1
    alpha_background_rgb: Tuple[int, int, int] = (255, 255, 255)


@dataclass(frozen=True)
class QualityThresholds:
    """Heuristic thresholds for image quality classification.

    These thresholds are tuned for typical indoor classroom photographs and
    general sRGB imagery; they do not directly guarantee downstream detector
    accuracy.
    """

    # Brightness (mean luminance in [0, 255])
    very_dark_luminance: float = 50.0
    dark_luminance: float = 90.0
    bright_luminance: float = 175.0
    very_bright_luminance: float = 215.0

    # Exposure clipping ratios (fraction of pixels near 0 or 255)
    clip_dark_value: int = 10
    clip_bright_value: int = 245
    underexposed_clip_ratio: float = 0.25
    overexposed_clip_ratio: float = 0.20

    # Contrast (luminance standard deviation)
    low_contrast_std: float = 35.0
    high_contrast_std: float = 75.0

    # Sharpness (Laplacian variance on luminance)
    very_blurry_laplacian_var: float = 30.0
    blurry_laplacian_var: float = 100.0
    sharp_laplacian_var: float = 300.0

    # Noise (Immerkaer L1 sigma estimate and impulse ratio)
    moderate_noise_sigma: float = 4.0
    high_noise_sigma: float = 10.0
    impulse_diff_threshold: int = 60
    impulse_noise_ratio_threshold: float = 0.005


@dataclass(frozen=True)
class AlgorithmParams:
    """Configurable parameters for individual DIP algorithms."""

    # Aspect-ratio-preserving resize
    max_dimension: int = 1280

    # Gaussian blur (noise reduction)
    gaussian_kernel_size: int = 3
    gaussian_sigma: float = 0.8

    # Bilateral filter (edge-preserving denoising)
    bilateral_diameter: int = 7
    bilateral_sigma_color: float = 50.0
    bilateral_sigma_space: float = 50.0
    bilateral_low_light_diameter: int = 9
    bilateral_low_light_sigma_color: float = 65.0
    bilateral_low_light_sigma_space: float = 65.0

    # CLAHE on LAB L-channel
    clahe_clip_limit_balanced: float = 1.6
    clahe_clip_limit_low_light: float = 2.6
    clahe_clip_limit_adaptive_mild: float = 1.5
    clahe_clip_limit_adaptive_strong: float = 2.4
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)

    # Adaptive gamma correction
    gamma_target_luminance: float = 128.0
    gamma_min: float = 0.45
    gamma_max: float = 2.2
    gamma_low_light_min: float = 0.45
    gamma_low_light_max: float = 1.05
    gamma_skip_tolerance: float = 0.08  # Skip if |gamma - 1.0| < tolerance

    # Unsharp masking
    unsharp_kernel_size: int = 5
    unsharp_sigma: float = 1.2
    unsharp_amount_balanced: float = 0.5
    unsharp_amount_adaptive: float = 0.65
    unsharp_amount_max: float = 1.2
    unsharp_threshold: int = 3

    # Canny edge detection (analysis only, never primary YOLO input)
    canny_sigma: float = 0.33
    canny_min_lower: int = 30
    canny_max_upper: int = 200
    canny_blur_kernel_size: int = 5

    # Morphological operations for edge map analysis
    morph_kernel_size: int = 3
    morph_open_iterations: int = 1
    morph_close_iterations: int = 1

    # Histogram bins
    histogram_bins: int = 256


@dataclass(frozen=True)
class PreprocessingConfig:
    """Top-level configuration bundle for the preprocessing pipeline."""

    validation: ValidationConfig = field(default_factory=ValidationConfig)
    quality: QualityThresholds = field(default_factory=QualityThresholds)
    algorithms: AlgorithmParams = field(default_factory=AlgorithmParams)
    enable_resize: bool = True
    default_mode: ProcessingMode = ProcessingMode.ADAPTIVE


@dataclass(frozen=True)
class DetectionDefaults:
    """Environment-configurable defaults for YOLO11n chair detection."""

    weights_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("CHAIRVISION_WEIGHTS_PATH", str(DEFAULT_WEIGHTS_PATH))
        )
    )
    coco_chair_class_id: int = 56
    chair_class_name: str = "chair"
    confidence_min: float = 0.10
    confidence_max: float = 0.90
    confidence_default: float = float(os.getenv("CHAIRVISION_CONFIDENCE", "0.25"))
    iou_min: float = 0.10
    iou_max: float = 0.90
    iou_default: float = float(os.getenv("CHAIRVISION_IOU", "0.45"))
    imgsz_default: int = int(os.getenv("CHAIRVISION_IMGSZ", "640"))
    max_det_min: int = 1
    max_det_max: int = 1000
    max_det_default: int = int(os.getenv("CHAIRVISION_MAX_DET", "300"))
    device_default: DevicePreference = DevicePreference(
        os.getenv("CHAIRVISION_DEVICE", "auto").lower()
    )
    processing_mode_default: ProcessingMode = ProcessingMode(
        os.getenv("CHAIRVISION_MODE", "adaptive").lower()
    )
    min_box_side_px: float = 2.0
    row_grouping_tolerance_factor: float = 0.65
    eval_iou_threshold: float = 0.50
    duplicate_iou_threshold: float = 0.55


@dataclass(frozen=True)
class TilingDefaults:
    """Configurable defaults and safety limits for overlapping tiled inference."""

    tile_size: int = 640
    allowed_tile_sizes: Tuple[int, ...] = (640, 960)
    overlap_x: float = 0.20
    overlap_y: float = 0.20
    allowed_overlaps: Tuple[float, ...] = (0.15, 0.20, 0.25)
    imgsz: int = 640
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    fusion_dup_iou_threshold: float = 0.50
    boundary_containment_threshold: float = 0.85
    # Phase 7B multi-signal cross-source / cross-tile offset duplicate suppression
    offset_dup_iou_threshold: float = 0.38
    offset_dup_area_ratio_min: float = 0.50
    offset_dup_aspect_sim_min: float = 0.55
    offset_dup_center_dist_max: float = 0.22
    # Phase 7B conservative unmatched low-confidence tile FP guard (FUSED mode only)
    enable_unmatched_tile_guard: bool = True
    global_corroboration_iou: float = 0.20
    unmatched_tile_min_confidence: float = 0.35
    unmatched_edge_min_confidence: float = 0.42
    max_tiles: int = 25
    max_image_dimension: int = 8192
    max_accepted_detections: int = 500


@dataclass(frozen=True)
class AutoProfileThresholds:
    """Bounded scene-aware escalation heuristics for AUTO detection profile."""

    high_res_min_longest_side: int = 1600
    dense_count_escalate_960: int = 8
    dense_count_escalate_fused: int = 16
    moderate_small_count_escalate_fused: int = 10
    low_light_mean_lum: float = 85.0
    min_count_for_low_light_escalate: int = 2
    low_conf_threshold: float = 0.45
    low_conf_ratio_escalate: float = 0.35
    small_box_area_ratio: float = 0.015
    small_box_ratio_escalate_960: float = 0.20
    small_box_ratio_escalate_fused: float = 0.25
    overlap_iou_indicator: float = 0.25
    max_escalations: int = 1
