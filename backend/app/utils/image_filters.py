"""Reusable spatial filtering and resizing DIP operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class ResizeResult:
    """Result and scale metadata for aspect-ratio-preserving resizing."""

    image: np.ndarray
    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    scale_x: float
    scale_y: float
    resized: bool


def _validate_image_array(image: np.ndarray, fn_name: str) -> None:
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError(f"{fn_name} received an empty or invalid image array.")


def _ensure_odd_positive(value: int, name: str) -> int:
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}.")
    return value if value % 2 == 1 else value + 1


def resize_aspect_ratio(
    image: np.ndarray,
    max_dimension: int = 1280,
) -> ResizeResult:
    """Downscale an image while preserving aspect ratio if larger than max_dimension.

    Never upscales images whose longest edge is already <= max_dimension.
    Uses ``cv2.INTER_AREA`` for high-quality anti-aliased downsampling.
    """
    _validate_image_array(image, "resize_aspect_ratio")
    if max_dimension < 1:
        raise ValueError(f"max_dimension must be >= 1, got {max_dimension}.")

    orig_h, orig_w = image.shape[:2]
    longest = max(orig_h, orig_w)

    if longest <= max_dimension:
        return ResizeResult(
            image=image.copy(),
            original_width=orig_w,
            original_height=orig_h,
            processed_width=orig_w,
            processed_height=orig_h,
            scale_x=1.0,
            scale_y=1.0,
            resized=False,
        )

    scale = max_dimension / float(longest)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    actual_scale_x = new_w / float(orig_w)
    actual_scale_y = new_h / float(orig_h)

    return ResizeResult(
        image=resized,
        original_width=orig_w,
        original_height=orig_h,
        processed_width=new_w,
        processed_height=new_h,
        scale_x=actual_scale_x,
        scale_y=actual_scale_y,
        resized=True,
    )


def apply_gaussian_denoise(
    image: np.ndarray,
    kernel_size: int = 3,
    sigma: float = 0.8,
) -> np.ndarray:
    """Apply isotropic Gaussian smoothing to suppress high-frequency noise."""
    _validate_image_array(image, "apply_gaussian_denoise")
    if sigma < 0:
        raise ValueError(f"Gaussian sigma must be >= 0, got {sigma}.")
    k = _ensure_odd_positive(kernel_size, "kernel_size")
    return cv2.GaussianBlur(image, (k, k), sigmaX=sigma, sigmaY=sigma)


def apply_bilateral_filter(
    image: np.ndarray,
    diameter: int = 7,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
) -> np.ndarray:
    """Apply edge-preserving bilateral filtering to reduce noise without blurring edges."""
    _validate_image_array(image, "apply_bilateral_filter")
    if diameter < 1:
        raise ValueError(f"Bilateral filter diameter must be >= 1, got {diameter}.")
    if sigma_color <= 0 or sigma_space <= 0:
        raise ValueError("Bilateral sigma_color and sigma_space must be > 0.")

    # OpenCV bilateralFilter expects CV_8U or CV_32F with 1 or 3 channels.
    if image.dtype != np.uint8:
        work = np.clip(image, 0, 255).astype(np.uint8)
    else:
        work = image

    return cv2.bilateralFilter(
        work,
        d=diameter,
        sigmaColor=float(sigma_color),
        sigmaSpace=float(sigma_space),
    )


def compute_output_shape(
    original_width: int,
    original_height: int,
    max_dimension: int,
) -> Tuple[int, int]:
    """Compute target ``(width, height)`` for aspect-ratio-preserving downscale."""
    longest = max(original_width, original_height)
    if longest <= max_dimension:
        return original_width, original_height
    scale = max_dimension / float(longest)
    return max(1, int(round(original_width * scale))), max(
        1, int(round(original_height * scale))
    )
