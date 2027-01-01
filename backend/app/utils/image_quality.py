"""Measurable heuristic image quality analysis for classroom photographs.

Limitations of heuristic image quality metrics:
- Global mean luminance and clipping ratios cannot distinguish intentionally dark
  or bright scenes (e.g., bright whiteboard/window backlighting) from poor exposure.
- Standard deviation contrast measures global dispersion only; it can be inflated
  by specular highlights or extreme background/foreground splits.
- Laplacian variance depends on scene texture density as well as focus sharpness;
  a sharp uniform wall scores lower than a noisy textured carpet.
- Immerkaer's noise estimator assumes additive white Gaussian noise and can be
  biased upward by fine repetitive textures (e.g., ceiling tiles, fabric mesh) or
  strong edges. Pairing it with the MAD-scaled estimate and impulse-noise ratio
  reduces false positives on sparse edges and salt-and-pepper noise.
- Better classical quality metrics do NOT necessarily guarantee higher downstream
  object detection accuracy (e.g., over-sharpening or aggressive CLAHE can create
  artifacts that degrade detector confidence).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from app.core.config import QualityThresholds

# Immerkaer (1996) 3x3 zero-mean Laplacian-like noise estimation kernel.
_IMMERKAER_KERNEL = np.array(
    [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]],
    dtype=np.float32,
)
_MAD_SCALE_FACTOR = 0.6744897501960817  # Phi^{-1}(0.75) for standard normal
_IMMERKAER_L2_NORM = 6.0  # sqrt(sum(K_ij^2)) = sqrt(36)


@dataclass(frozen=True)
class ImageQualityMetrics:
    """Measurable quality metrics computed on an image's BT.601 luminance."""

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
    recommendations: List[str] = field(default_factory=list)


def _to_luminance(image: np.ndarray) -> np.ndarray:
    """Convert a BGR or grayscale uint8 image to 2D BT.601 luminance."""
    if image is None or image.size == 0:
        raise ValueError("Input image for quality analysis is empty.")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported image shape for quality analysis: {image.shape}")


def estimate_noise_metrics(
    gray: np.ndarray,
    impulse_diff_threshold: int = 60,
) -> Tuple[float, float, float]:
    """Estimate Gaussian and impulse noise levels on a grayscale image.

    Returns:
        Tuple of ``(noise_sigma_l1, noise_sigma_mad, impulse_noise_ratio)``.
        - ``noise_sigma_l1``: Immerkaer (1996) L1 estimator (fast, sensitive to
          both Gaussian and impulse noise).
        - ``noise_sigma_mad``: MAD-scaled robust Immerkaer response (immune to
          sparse edges and isolated impulse pixels).
        - ``impulse_noise_ratio``: Fraction of extreme pixels (0 or 255) that
          differ sharply from their 3x3 median neighborhood.
    """
    h, w = gray.shape[:2]
    if h < 3 or w < 3:
        return 0.0, 0.0, 0.0

    gray_f = gray.astype(np.float32)
    conv = cv2.filter2D(gray_f, cv2.CV_32F, _IMMERKAER_KERNEL, borderType=cv2.BORDER_REFLECT)
    # Exclude 1-pixel border to match Immerkaer's interior formulation.
    interior = np.abs(conv[1:-1, 1:-1])

    sigma_l1 = float(
        np.sqrt(np.pi / 2.0) * (np.sum(interior) / (6.0 * (w - 2) * (h - 2)))
    )
    sigma_mad = float(np.median(interior) / (_MAD_SCALE_FACTOR * _IMMERKAER_L2_NORM))

    # Impulse (salt-and-pepper) noise ratio via 3x3 median residual at 0/255.
    median_img = cv2.medianBlur(gray, 3)
    diff = np.abs(gray.astype(np.int16) - median_img.astype(np.int16))
    extreme_mask = (gray == 0) | (gray == 255)
    impulse_mask = extreme_mask & (diff >= impulse_diff_threshold)
    impulse_ratio = float(np.count_nonzero(impulse_mask)) / float(gray.size)

    return sigma_l1, sigma_mad, impulse_ratio


def classify_brightness(mean_lum: float, t: QualityThresholds) -> str:
    if mean_lum < t.very_dark_luminance:
        return "very_dark"
    if mean_lum < t.dark_luminance:
        return "dark"
    if mean_lum <= t.bright_luminance:
        return "normal"
    if mean_lum <= t.very_bright_luminance:
        return "bright"
    return "very_bright"


def classify_exposure(
    mean_lum: float,
    clipped_dark_ratio: float,
    clipped_bright_ratio: float,
    t: QualityThresholds,
) -> str:
    if (
        clipped_dark_ratio >= t.underexposed_clip_ratio
        or mean_lum < t.very_dark_luminance
    ):
        return "underexposed"
    if (
        clipped_bright_ratio >= t.overexposed_clip_ratio
        or mean_lum > t.very_bright_luminance
    ):
        return "overexposed"
    return "balanced"


def classify_contrast(contrast_std: float, t: QualityThresholds) -> str:
    if contrast_std < t.low_contrast_std:
        return "low"
    if contrast_std > t.high_contrast_std:
        return "high"
    return "normal"


def classify_sharpness(lap_var: float, t: QualityThresholds) -> str:
    if lap_var < t.very_blurry_laplacian_var:
        return "very_blurry"
    if lap_var < t.blurry_laplacian_var:
        return "blurry"
    if lap_var < t.sharp_laplacian_var:
        return "moderate"
    return "sharp"


def classify_noise(
    noise_sigma: float,
    noise_sigma_mad: float,
    impulse_ratio: float,
    t: QualityThresholds,
) -> str:
    effective_sigma = max(noise_sigma, noise_sigma_mad)
    if (
        effective_sigma >= t.high_noise_sigma
        or impulse_ratio >= t.impulse_noise_ratio_threshold * 2.0
    ):
        return "high"
    if (
        effective_sigma >= t.moderate_noise_sigma
        or impulse_ratio >= t.impulse_noise_ratio_threshold
    ):
        return "moderate"
    return "low"


def build_recommendations(
    brightness_class: str,
    exposure_class: str,
    contrast_class: str,
    sharpness_class: str,
    noise_class: str,
    impulse_ratio: float,
    t: QualityThresholds,
) -> List[str]:
    """Generate actionable, conservative preprocessing recommendations."""
    recs: List[str] = []

    if brightness_class in ("very_dark", "dark") or exposure_class == "underexposed":
        recs.append("Apply adaptive gamma brightening to lift shadow detail.")
    elif brightness_class == "very_bright" or exposure_class == "overexposed":
        recs.append(
            "Apply mild gamma darkening to compress highlights (clipped detail cannot be recovered)."
        )

    if contrast_class == "low":
        recs.append("Apply CLAHE on LAB luminance channel to improve local contrast.")

    if impulse_ratio >= t.impulse_noise_ratio_threshold:
        recs.append(
            "Detected elevated impulse (salt-and-pepper) noise; apply mild Gaussian/bilateral smoothing carefully."
        )
    elif noise_class in ("moderate", "high"):
        recs.append("Apply edge-preserving bilateral denoising before any sharpening.")

    if sharpness_class in ("very_blurry", "blurry") and noise_class != "high":
        recs.append("Apply conservative unsharp masking to enhance edge clarity.")
    elif sharpness_class in ("very_blurry", "blurry") and noise_class == "high":
        recs.append(
            "Image is both blurry and noisy; prioritize denoising and avoid aggressive sharpening."
        )

    if not recs:
        recs.append("Image quality metrics are balanced; minimal enhancement recommended.")

    return recs


def analyze_image_quality(
    image: np.ndarray,
    thresholds: Optional[QualityThresholds] = None,
) -> ImageQualityMetrics:
    """Compute measurable heuristic quality metrics for a BGR or grayscale image."""
    t = thresholds or QualityThresholds()
    gray = _to_luminance(image)
    height, width = gray.shape[:2]
    megapixels = (width * height) / 1_000_000.0

    gray_f = gray.astype(np.float64)
    mean_luminance = float(np.mean(gray_f))
    contrast_std = float(np.std(gray_f))

    clipped_dark_ratio = float(np.count_nonzero(gray <= t.clip_dark_value)) / float(gray.size)
    clipped_bright_ratio = float(np.count_nonzero(gray >= t.clip_bright_value)) / float(
        gray.size
    )

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness_laplacian_var = float(laplacian.var())

    noise_sigma, noise_sigma_mad, impulse_ratio = estimate_noise_metrics(
        gray, impulse_diff_threshold=t.impulse_diff_threshold
    )

    brightness_class = classify_brightness(mean_luminance, t)
    exposure_class = classify_exposure(
        mean_luminance, clipped_dark_ratio, clipped_bright_ratio, t
    )
    contrast_class = classify_contrast(contrast_std, t)
    sharpness_class = classify_sharpness(sharpness_laplacian_var, t)
    noise_class = classify_noise(noise_sigma, noise_sigma_mad, impulse_ratio, t)

    recommendations = build_recommendations(
        brightness_class=brightness_class,
        exposure_class=exposure_class,
        contrast_class=contrast_class,
        sharpness_class=sharpness_class,
        noise_class=noise_class,
        impulse_ratio=impulse_ratio,
        t=t,
    )

    return ImageQualityMetrics(
        width=width,
        height=height,
        megapixels=round(megapixels, 6),
        mean_luminance=round(mean_luminance, 4),
        brightness_class=brightness_class,
        clipped_dark_ratio=round(clipped_dark_ratio, 6),
        clipped_bright_ratio=round(clipped_bright_ratio, 6),
        exposure_class=exposure_class,
        contrast_std=round(contrast_std, 4),
        contrast_class=contrast_class,
        sharpness_laplacian_var=round(sharpness_laplacian_var, 4),
        sharpness_class=sharpness_class,
        noise_sigma=round(noise_sigma, 4),
        noise_sigma_mad=round(noise_sigma_mad, 4),
        impulse_noise_ratio=round(impulse_ratio, 6),
        noise_class=noise_class,
        recommendations=recommendations,
    )
