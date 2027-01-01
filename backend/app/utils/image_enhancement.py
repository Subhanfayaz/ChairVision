"""Contrast, brightness, and sharpness enhancement algorithms for BGR images.

Color-space invariant: CLAHE operates strictly on the CIELAB luminance (L)
channel so chromaticity (a, b) is preserved and unnecessary color distortion is
avoided.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class GammaResult:
    """Output and diagnostic metadata from adaptive gamma correction."""

    image: np.ndarray
    gamma: float
    mean_luminance_before: float
    skipped: bool
    reason: str


def _validate_bgr(image: np.ndarray, fn_name: str) -> None:
    if (
        image is None
        or not isinstance(image, np.ndarray)
        or image.size == 0
        or image.ndim != 3
        or image.shape[2] != 3
    ):
        raise ValueError(f"{fn_name} expects a non-empty 3-channel BGR image array.")


def _ensure_odd_positive(value: int, name: str) -> int:
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}.")
    return value if value % 2 == 1 else value + 1


def apply_clahe_lab(
    image_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE strictly to the L channel of the CIELAB color space."""
    _validate_bgr(image_bgr, "apply_clahe_lab")
    if clip_limit <= 0:
        raise ValueError(f"CLAHE clip_limit must be > 0, got {clip_limit}.")
    if tile_grid_size[0] < 1 or tile_grid_size[1] < 1:
        raise ValueError(f"CLAHE tile_grid_size must be positive, got {tile_grid_size}.")

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    lab_enhanced = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)


def compute_adaptive_gamma(
    image_bgr: np.ndarray,
    target_luminance: float = 128.0,
    gamma_min: float = 0.45,
    gamma_max: float = 2.2,
) -> Tuple[float, float]:
    """Compute adaptive power-law gamma exponent from mean BT.601 luminance.

    Formula:
        ``gamma = ln(target / 255) / ln(mean_lum / 255)``

    Under the transform ``s = 255 * (r / 255) ** gamma``:
    - Dark images (mean_lum < target) yield ``gamma < 1.0`` (brightening).
    - Bright images (mean_lum > target) yield ``gamma > 1.0`` (darkening).
    - Pure black (mean_lum <= 1) or pure white (mean_lum >= 254) returns 1.0
      to avoid division by zero or degenerate amplification.

    Returns:
        Tuple of ``(clamped_gamma, mean_luminance)``.
    """
    _validate_bgr(image_bgr, "compute_adaptive_gamma")
    if not (0.0 < target_luminance < 255.0):
        raise ValueError(
            f"target_luminance must be in (0, 255), got {target_luminance}."
        )
    if gamma_min <= 0 or gamma_max < gamma_min:
        raise ValueError(
            f"Invalid gamma clamp range: [{gamma_min}, {gamma_max}]."
        )

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mean_lum = float(np.mean(gray))

    # Avoid degenerate log(0) / division by log(1) on uniform black/white images.
    if mean_lum <= 1.0 or mean_lum >= 254.0:
        return 1.0, mean_lum

    target_norm = target_luminance / 255.0
    lum_norm = mean_lum / 255.0
    raw_gamma = np.log(target_norm) / np.log(lum_norm)
    clamped = float(np.clip(raw_gamma, gamma_min, gamma_max))
    return clamped, mean_lum


def apply_gamma_correction(image_bgr: np.ndarray, gamma: float) -> np.ndarray:
    """Apply power-law gamma correction via a precomputed 256-entry LUT."""
    _validate_bgr(image_bgr, "apply_gamma_correction")
    if gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma}.")

    normalized = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip(np.rint(np.power(normalized, float(gamma)) * 255.0), 0, 255).astype(
        np.uint8
    )
    return cv2.LUT(image_bgr, lut)


def apply_adaptive_gamma(
    image_bgr: np.ndarray,
    target_luminance: float = 128.0,
    gamma_min: float = 0.45,
    gamma_max: float = 2.2,
    skip_tolerance: float = 0.08,
) -> GammaResult:
    """Compute and apply adaptive gamma correction if deviation exceeds tolerance."""
    gamma, mean_lum = compute_adaptive_gamma(
        image_bgr,
        target_luminance=target_luminance,
        gamma_min=gamma_min,
        gamma_max=gamma_max,
    )

    if abs(gamma - 1.0) < skip_tolerance:
        reason = (
            "Uniform extreme luminance; gamma skipped."
            if (mean_lum <= 1.0 or mean_lum >= 254.0)
            else f"Computed gamma {gamma:.3f} within skip tolerance {skip_tolerance:.2f}."
        )
        return GammaResult(
            image=image_bgr.copy(),
            gamma=1.0,
            mean_luminance_before=mean_lum,
            skipped=True,
            reason=reason,
        )

    corrected = apply_gamma_correction(image_bgr, gamma)
    return GammaResult(
        image=corrected,
        gamma=gamma,
        mean_luminance_before=mean_lum,
        skipped=False,
        reason=f"Applied gamma={gamma:.3f} toward target luminance {target_luminance:.1f}.",
    )


def apply_unsharp_mask(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 1.2,
    amount: float = 0.5,
    threshold: int = 3,
) -> np.ndarray:
    """Apply thresholded unsharp masking to enhance edges without amplifying flat noise.

    Formula:
        ``detail = I - G_sigma * I``
        ``I_sharp = I + amount * detail``   where ``|detail| >= threshold``
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("apply_unsharp_mask expects a non-empty image array.")
    if amount < 0:
        raise ValueError(f"Unsharp amount must be >= 0, got {amount}.")
    if threshold < 0:
        raise ValueError(f"Unsharp threshold must be >= 0, got {threshold}.")

    if amount == 0.0:
        return image.copy()

    k = _ensure_odd_positive(kernel_size, "kernel_size")
    blurred = cv2.GaussianBlur(image, (k, k), sigmaX=float(sigma), sigmaY=float(sigma))

    img_f = image.astype(np.float32)
    detail = img_f - blurred.astype(np.float32)

    if threshold > 0:
        mask = np.abs(detail) >= float(threshold)
        sharpened = np.where(mask, img_f + float(amount) * detail, img_f)
    else:
        sharpened = img_f + float(amount) * detail

    return np.clip(np.rint(sharpened), 0, 255).astype(np.uint8)
