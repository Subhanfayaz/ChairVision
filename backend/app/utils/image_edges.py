"""Grayscale conversion, Canny edge detection, and morphological edge analysis.

IMPORTANT: Grayscale images and edge maps produced by this module are intended
for analysis, visualization, and course comparison only. They must NOT be used
as the primary input tensor to YOLO11n, which expects 3-channel color images.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CannyResult:
    """Binary Canny edge map with the automatically selected hysteresis thresholds."""

    edge_map: np.ndarray
    lower_threshold: int
    upper_threshold: int
    median_intensity: float


def _ensure_odd_positive(value: int, name: str) -> int:
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}.")
    return value if value % 2 == 1 else value + 1


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR uint8 image to single-channel BT.601 grayscale."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("convert_to_grayscale expects a non-empty image array.")
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")


def apply_canny_edges(
    image: np.ndarray,
    sigma: float = 0.33,
    min_lower: int = 30,
    max_upper: int = 200,
    blur_kernel_size: int = 5,
) -> CannyResult:
    """Compute Canny edges using median-based adaptive hysteresis thresholds.

    Thresholds:
        ``lower = max(min_lower, int((1.0 - sigma) * median))``
        ``upper = min(max_upper, int((1.0 + sigma) * median))``
    """
    gray = convert_to_grayscale(image)
    k = _ensure_odd_positive(blur_kernel_size, "blur_kernel_size")
    smoothed = cv2.GaussianBlur(gray, (k, k), 0)

    median_val = float(np.median(smoothed))
    lower = max(int(min_lower), int(max(0.0, (1.0 - sigma) * median_val)))
    upper = min(int(max_upper), int(min(255.0, (1.0 + sigma) * median_val)))

    # Guarantee valid hysteresis ordering even on extreme uniform images.
    if upper <= lower:
        lower = min(int(min_lower), 254)
        upper = max(lower + 1, min(int(max_upper), 255))

    edge_map = cv2.Canny(smoothed, threshold1=lower, threshold2=upper)
    return CannyResult(
        edge_map=edge_map,
        lower_threshold=lower,
        upper_threshold=upper,
        median_intensity=round(median_val, 4),
    )


def _directional_opening_kernels(kernel_size: int) -> list[np.ndarray]:
    """Build directional line structuring elements (H, V, main/anti-diagonals).

    A dense square (e.g., 3x3 MORPH_RECT) opening erodes all 1-pixel-wide Canny
    edges to zero. Taking the union of directional openings removes isolated
    single-pixel speckles while preserving continuous 1-pixel structural edges.
    """
    k = max(3, kernel_size)
    center = k // 2

    horiz = np.zeros((k, k), dtype=np.uint8)
    horiz[center, :] = 1

    vert = np.zeros((k, k), dtype=np.uint8)
    vert[:, center] = 1

    diag_main = np.eye(k, dtype=np.uint8)
    diag_anti = np.fliplr(diag_main).copy()
    return [horiz, vert, diag_main, diag_anti]


def apply_morphological_edges(
    edge_map: np.ndarray,
    kernel_size: int = 3,
    open_iterations: int = 1,
    close_iterations: int = 1,
) -> np.ndarray:
    """Refine a binary 1-pixel Canny edge map using morphological closing & opening.

    Pipeline:
    1. **Directional Opening** (union of H/V/diagonal openings): removes isolated
       stray edge pixels while preserving 1-pixel-wide continuous contours (a
       square 3x3 opening would erase thin Canny edges entirely).
    2. **Morphological Closing** (square structuring element): bridges small
       gaps along broken structural contours.
    """
    if (
        edge_map is None
        or not isinstance(edge_map, np.ndarray)
        or edge_map.size == 0
        or edge_map.ndim != 2
    ):
        raise ValueError("apply_morphological_edges expects a non-empty 2D edge map.")
    if open_iterations < 0 or close_iterations < 0:
        raise ValueError("Morphological iteration counts must be >= 0.")

    k = _ensure_odd_positive(kernel_size, "kernel_size")
    refined = edge_map.copy()

    if open_iterations > 0:
        dir_kernels = _directional_opening_kernels(k)
        opened_union = np.zeros_like(refined)
        for dk in dir_kernels:
            opened_dir = cv2.morphologyEx(
                refined, cv2.MORPH_OPEN, dk, iterations=open_iterations
            )
            opened_union = cv2.bitwise_or(opened_union, opened_dir)
        refined = opened_union

    if close_iterations > 0:
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        refined = cv2.morphologyEx(
            refined, cv2.MORPH_CLOSE, close_kernel, iterations=close_iterations
        )
    return refined
