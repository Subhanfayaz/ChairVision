"""Tests for heuristic image quality metrics and edge cases."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.utils.image_quality import analyze_image_quality


def _make_textured_scene(width: int = 320, height: int = 240) -> np.ndarray:
    img = np.full((height, width, 3), 128, dtype=np.uint8)
    for y in range(20, height - 20, 40):
        for x in range(20, width - 20, 60):
            cv2.rectangle(img, (x, y), (x + 40, y + 25), (60, 110, 180), -1)
            cv2.rectangle(img, (x, y), (x + 40, y + 25), (25, 25, 25), 2)
    return img


def test_uniform_black_image_metrics() -> None:
    black = np.zeros((100, 100, 3), dtype=np.uint8)
    q = analyze_image_quality(black)
    assert q.width == 100 and q.height == 100
    assert q.mean_luminance == 0.0
    assert q.brightness_class == "very_dark"
    assert q.exposure_class == "underexposed"
    assert q.contrast_std == 0.0
    assert q.contrast_class == "low"
    assert q.sharpness_laplacian_var == 0.0
    assert q.noise_sigma == 0.0
    assert q.noise_sigma_mad == 0.0
    assert q.impulse_noise_ratio == 0.0
    assert len(q.recommendations) >= 1


def test_uniform_white_image_metrics() -> None:
    white = np.full((100, 100, 3), 255, dtype=np.uint8)
    q = analyze_image_quality(white)
    assert q.mean_luminance == 255.0
    assert q.brightness_class == "very_bright"
    assert q.exposure_class == "overexposed"
    assert q.contrast_std == 0.0
    assert q.noise_sigma == 0.0
    assert q.impulse_noise_ratio == 0.0


def test_low_contrast_classification() -> None:
    scene = _make_textured_scene()
    low_c = np.clip((scene.astype(np.float32) - 128.0) * 0.2 + 128.0, 0, 255).astype(np.uint8)
    q = analyze_image_quality(low_c)
    assert q.contrast_class == "low"


def test_blurry_vs_sharp_laplacian_variance() -> None:
    sharp = _make_textured_scene()
    blurry = cv2.GaussianBlur(sharp, (11, 11), 3.5)
    q_sharp = analyze_image_quality(sharp)
    q_blurry = analyze_image_quality(blurry)
    assert q_sharp.sharpness_laplacian_var > q_blurry.sharpness_laplacian_var
    assert q_blurry.sharpness_class in ("very_blurry", "blurry")


def test_gaussian_noise_detected() -> None:
    rng = np.random.default_rng(7)
    base = np.full((240, 320, 3), 128, dtype=np.uint8)
    noisy = np.clip(base.astype(np.float32) + rng.normal(0, 18, base.shape), 0, 255).astype(np.uint8)
    q_clean = analyze_image_quality(base)
    q_noisy = analyze_image_quality(noisy)
    assert q_noisy.noise_sigma > q_clean.noise_sigma + 8.0
    assert q_noisy.noise_sigma_mad > 8.0
    assert q_noisy.noise_class == "high"


def test_salt_and_pepper_impulse_ratio_detected() -> None:
    rng = np.random.default_rng(11)
    base = np.full((200, 200, 3), 128, dtype=np.uint8)
    mask = rng.random((200, 200))
    base[mask < 0.02] = 0
    base[mask > 0.98] = 255
    q = analyze_image_quality(base)
    assert q.impulse_noise_ratio > 0.02
    assert q.noise_class == "high"


def test_empty_image_raises_value_error() -> None:
    with pytest.raises(ValueError):
        analyze_image_quality(np.array([], dtype=np.uint8))
