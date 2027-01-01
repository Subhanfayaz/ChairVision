"""Grayscale and CIELAB luminance histogram computation and statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import cv2
import numpy as np


@dataclass(frozen=True)
class HistogramData:
    """Histogram distribution and summary statistics for a single 8-bit channel."""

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


def compute_channel_histogram(
    channel: np.ndarray,
    channel_name: str,
    bins: int = 256,
) -> HistogramData:
    """Compute an exact pixel-conserving histogram for a single 2D uint8 channel."""
    if (
        channel is None
        or not isinstance(channel, np.ndarray)
        or channel.size == 0
        or channel.ndim != 2
    ):
        raise ValueError(
            f"compute_channel_histogram expects a non-empty 2D array for '{channel_name}'."
        )
    if bins < 1 or bins > 256:
        raise ValueError(f"bins must be in [1, 256], got {bins}.")

    work = channel if channel.dtype == np.uint8 else np.clip(channel, 0, 255).astype(np.uint8)
    raw_hist = cv2.calcHist([work], [0], None, [bins], [0, 256]).flatten()
    counts = [int(round(v)) for v in raw_hist]
    total_pixels = int(work.size)
    normalized = [round(c / float(total_pixels), 8) for c in counts]

    vals = work.astype(np.float64)
    p05, median, p95 = np.percentile(vals, [5, 50, 95])

    return HistogramData(
        channel=channel_name,
        bins=bins,
        total_pixels=total_pixels,
        counts=counts,
        normalized=normalized,
        mean=round(float(np.mean(vals)), 4),
        std=round(float(np.std(vals)), 4),
        median=round(float(median), 4),
        p05=round(float(p05), 4),
        p95=round(float(p95), 4),
    )


def compute_grayscale_and_luminance_histograms(
    image_bgr: np.ndarray,
    bins: int = 256,
) -> Dict[str, HistogramData]:
    """Compute both BT.601 grayscale and CIELAB L-channel histograms for a BGR image."""
    if (
        image_bgr is None
        or not isinstance(image_bgr, np.ndarray)
        or image_bgr.size == 0
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
    ):
        raise ValueError(
            "compute_grayscale_and_luminance_histograms expects a non-empty 3-channel BGR image."
        )

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    lab_l = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]

    return {
        "grayscale": compute_channel_histogram(gray, "grayscale_bt601", bins=bins),
        "lab_luminance": compute_channel_histogram(lab_l, "lab_luminance", bins=bins),
    }
