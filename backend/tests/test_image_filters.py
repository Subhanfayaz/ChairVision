"""Tests for reusable DIP filters, enhancement, edge detection, and histograms."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.utils.image_edges import (
    apply_canny_edges,
    apply_morphological_edges,
    convert_to_grayscale,
)
from app.utils.image_enhancement import (
    apply_adaptive_gamma,
    apply_clahe_lab,
    apply_unsharp_mask,
    compute_adaptive_gamma,
)
from app.utils.image_filters import (
    apply_bilateral_filter,
    apply_gaussian_denoise,
    resize_aspect_ratio,
)
from app.utils.image_histogram import compute_grayscale_and_luminance_histograms
from app.utils.image_quality import analyze_image_quality


def _sample_scene(w: int = 320, h: int = 240) -> np.ndarray:
    img = np.full((h, w, 3), (110, 120, 130), dtype=np.uint8)
    cv2.rectangle(img, (40, 50), (140, 180), (40, 90, 200), -1)
    cv2.rectangle(img, (180, 70), (280, 200), (180, 120, 50), -1)
    return img


def test_resize_preserves_aspect_ratio_landscape_and_portrait() -> None:
    landscape = np.zeros((1080, 1920, 3), dtype=np.uint8)
    res_l = resize_aspect_ratio(landscape, max_dimension=1280)
    assert res_l.resized is True
    assert res_l.processed_width == 1280
    assert res_l.processed_height == 720
    assert pytest.approx(res_l.processed_width / res_l.processed_height, rel=1e-2) == (1920 / 1080)

    portrait = np.zeros((1600, 800, 3), dtype=np.uint8)
    res_p = resize_aspect_ratio(portrait, max_dimension=1280)
    assert res_p.resized is True
    assert res_p.processed_height == 1280
    assert res_p.processed_width == 640


def test_resize_does_not_upscale_small_images() -> None:
    small = np.zeros((240, 320, 3), dtype=np.uint8)
    res = resize_aspect_ratio(small, max_dimension=1280)
    assert res.resized is False
    assert (res.processed_width, res.processed_height) == (320, 240)
    assert res.scale_x == 1.0 and res.scale_y == 1.0


def test_gaussian_and_bilateral_reduce_noise() -> None:
    rng = np.random.default_rng(123)
    clean = _sample_scene()
    noisy = np.clip(clean.astype(np.float32) + rng.normal(0, 18, clean.shape), 0, 255).astype(
        np.uint8
    )

    q_before = analyze_image_quality(noisy)
    g_out = apply_gaussian_denoise(noisy, kernel_size=3, sigma=1.0)
    b_out = apply_bilateral_filter(noisy, diameter=7, sigma_color=60, sigma_space=60)

    assert g_out.shape == noisy.shape and g_out.dtype == np.uint8
    assert b_out.shape == noisy.shape and b_out.dtype == np.uint8
    assert analyze_image_quality(g_out).noise_sigma < q_before.noise_sigma
    assert analyze_image_quality(b_out).noise_sigma < q_before.noise_sigma


def test_clahe_lab_increases_low_contrast_and_preserves_shape() -> None:
    scene = _sample_scene()
    low_c = np.clip((scene.astype(np.float32) - 128.0) * 0.25 + 128.0, 0, 255).astype(np.uint8)
    out = apply_clahe_lab(low_c, clip_limit=2.5, tile_grid_size=(8, 8))
    assert out.shape == low_c.shape
    assert out.dtype == np.uint8
    assert analyze_image_quality(out).contrast_std > analyze_image_quality(low_c).contrast_std


def test_adaptive_gamma_brightens_dark_and_handles_uniform_extremes() -> None:
    dark = np.full((120, 160, 3), 40, dtype=np.uint8)
    res = apply_adaptive_gamma(dark, target_luminance=128.0)
    assert res.skipped is False
    assert res.gamma < 1.0
    assert float(res.image.mean()) > float(dark.mean()) + 40.0

    # Uniform pure black & white must skip safely (no NaN / inf / crash)
    g_black, _ = compute_adaptive_gamma(np.zeros((32, 32, 3), dtype=np.uint8))
    g_white, _ = compute_adaptive_gamma(np.full((32, 32, 3), 255, dtype=np.uint8))
    assert g_black == 1.0
    assert g_white == 1.0


def test_unsharp_mask_increases_sharpness_of_blurred_image() -> None:
    scene = _sample_scene()
    blurred = cv2.GaussianBlur(scene, (9, 9), 2.5)
    sharpened = apply_unsharp_mask(blurred, kernel_size=5, sigma=1.2, amount=0.8, threshold=2)
    assert sharpened.shape == blurred.shape and sharpened.dtype == np.uint8
    assert (
        analyze_image_quality(sharpened).sharpness_laplacian_var
        > analyze_image_quality(blurred).sharpness_laplacian_var
    )


def test_canny_and_morphological_edge_maps() -> None:
    scene = _sample_scene()
    gray = convert_to_grayscale(scene)
    assert gray.shape == (240, 320) and gray.dtype == np.uint8

    canny = apply_canny_edges(gray)
    assert canny.edge_map.shape == gray.shape
    assert canny.edge_map.dtype == np.uint8
    assert set(np.unique(canny.edge_map)).issubset({0, 255})
    assert canny.upper_threshold > canny.lower_threshold

    morph = apply_morphological_edges(canny.edge_map, kernel_size=3, open_iterations=1, close_iterations=1)
    assert morph.shape == canny.edge_map.shape
    assert morph.dtype == np.uint8
    assert set(np.unique(morph)).issubset({0, 255})

    # Uniform black image should yield empty edge map cleanly
    uniform_canny = apply_canny_edges(np.zeros((64, 64, 3), dtype=np.uint8))
    assert np.count_nonzero(uniform_canny.edge_map) == 0


def test_morphological_edges_preserve_thin_contours_and_remove_speckles() -> None:
    edge_map = np.zeros((64, 64), dtype=np.uint8)
    # 1-pixel continuous horizontal contour with a 1-pixel gap
    edge_map[20, 10:25] = 255
    edge_map[20, 26:40] = 255
    # Isolated 1-pixel noise speckle
    edge_map[50, 50] = 255

    refined = apply_morphological_edges(edge_map, kernel_size=3, open_iterations=1, close_iterations=1)
    assert np.count_nonzero(refined[20, 10:40]) == 30  # contour preserved AND 1-px gap closed
    assert refined[50, 50] == 0  # isolated speckle suppressed


def test_histogram_pixel_conservation() -> None:
    scene = _sample_scene(w=320, h=240)
    expected_pixels = 320 * 240
    hists = compute_grayscale_and_luminance_histograms(scene, bins=256)
    for key in ("grayscale", "lab_luminance"):
        h = hists[key]
        assert h.bins == 256
        assert len(h.counts) == 256
        assert h.total_pixels == expected_pixels
        assert sum(h.counts) == expected_pixels
        assert pytest.approx(sum(h.normalized), abs=1e-4) == 1.0


def test_invalid_empty_arrays_raise() -> None:
    empty = np.array([], dtype=np.uint8)
    with pytest.raises(ValueError):
        resize_aspect_ratio(empty)
    with pytest.raises(ValueError):
        apply_gaussian_denoise(empty)
    with pytest.raises(ValueError):
        apply_bilateral_filter(empty)
    with pytest.raises(ValueError):
        apply_clahe_lab(empty)
    with pytest.raises(ValueError):
        apply_unsharp_mask(empty)
    with pytest.raises(ValueError):
        apply_canny_edges(empty)
    with pytest.raises(ValueError):
        apply_morphological_edges(empty)
