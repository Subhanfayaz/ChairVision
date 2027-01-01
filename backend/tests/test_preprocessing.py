"""Integration tests for the unified ChairVision PreprocessingService."""

from __future__ import annotations

import io

import cv2
import numpy as np
import pytest
from PIL import Image

from app.core.config import PreprocessingConfig, ProcessingMode
from app.core.exceptions import CorruptedImageError, EmptyImageError, PreprocessingError
from app.services.preprocessing_service import PreprocessingService


def _encode_jpeg(arr_bgr: np.ndarray, quality: int = 95) -> bytes:
    rgb = cv2.cvtColor(arr_bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _make_scene(w: int = 640, h: int = 480) -> np.ndarray:
    img = np.full((h, w, 3), (125, 130, 135), dtype=np.uint8)
    cv2.rectangle(img, (80, 140), (220, 360), (60, 100, 175), -1)
    cv2.rectangle(img, (80, 140), (220, 360), (20, 20, 20), 3)
    cv2.rectangle(img, (320, 160), (490, 380), (145, 95, 55), -1)
    cv2.rectangle(img, (320, 160), (490, 380), (20, 20, 20), 3)
    return img


@pytest.mark.parametrize("mode", list(ProcessingMode))
def test_all_modes_produce_consistent_outputs_and_timings(mode: ProcessingMode) -> None:
    service = PreprocessingService()
    raw = _encode_jpeg(_make_scene())
    result = service.process_bytes(raw, mode=mode)

    m = result.metadata
    assert m.selected_mode == mode
    assert result.original_image.dtype == np.uint8
    assert result.enhanced_image.dtype == np.uint8
    assert result.grayscale_image.dtype == np.uint8
    assert result.canny_edge_map.dtype == np.uint8
    assert result.morphological_edge_map.dtype == np.uint8

    # Consistent processed dimensions across output maps
    ph, pw = result.enhanced_image.shape[:2]
    assert result.enhanced_image.shape == (ph, pw, 3)
    assert result.grayscale_image.shape == (ph, pw)
    assert result.canny_edge_map.shape == (ph, pw)
    assert result.morphological_edge_map.shape == (ph, pw)
    assert (m.processed_dimensions.width, m.processed_dimensions.height) == (pw, ph)

    # Pixel conservation in histograms
    assert sum(m.original_histograms.grayscale.counts) == m.original_dimensions.width * m.original_dimensions.height
    assert sum(m.enhanced_histograms.grayscale.counts) == pw * ph
    assert sum(m.enhanced_histograms.lab_luminance.counts) == pw * ph

    # Timings recorded and non-negative
    assert m.total_processing_time_ms >= 0.0
    assert "validate_and_decode" in m.algorithm_timings_ms
    assert "canny_edge_detection" in m.algorithm_timings_ms


def test_original_mode_applies_no_enhancement_or_resize() -> None:
    service = PreprocessingService()
    large = _make_scene(1600, 1200)
    raw = _encode_jpeg(large)
    result = service.process_bytes(raw, mode=ProcessingMode.ORIGINAL)

    assert np.array_equal(result.original_image, result.enhanced_image)
    assert result.metadata.applied_algorithms == ["none"]
    assert result.metadata.coordinate_transform.resized is False
    assert result.metadata.coordinate_transform.scale_x == 1.0
    assert result.metadata.coordinate_transform.scale_y == 1.0
    assert (result.metadata.processed_dimensions.width, result.metadata.processed_dimensions.height) == (1600, 1200)


def test_coordinate_mapping_round_trip_on_resized_image() -> None:
    cfg = PreprocessingConfig(enable_resize=True)
    service = PreprocessingService(config=cfg)
    large = _make_scene(1920, 1080)
    result = service.process_bytes(_encode_jpeg(large), mode=ProcessingMode.BALANCED)

    ct = result.metadata.coordinate_transform
    assert ct.resized is True
    assert (ct.processed_width, ct.processed_height) == (1280, 720)

    orig_box = (120.0, 90.0, 960.0, 720.0)
    proc_box = ct.map_bbox_to_processed(*orig_box)
    mapped_back = ct.map_bbox_to_original(*proc_box)
    for expected, actual in zip(orig_box, mapped_back):
        assert pytest.approx(expected, abs=1.0) == actual


def test_low_light_mode_brightens_dark_image() -> None:
    service = PreprocessingService()
    dark = np.clip(_make_scene().astype(np.float32) * 0.25 + 8.0, 0, 255).astype(np.uint8)
    result = service.process_bytes(_encode_jpeg(dark), mode=ProcessingMode.LOW_LIGHT)

    oq = result.metadata.original_quality
    eq = result.metadata.enhanced_quality
    assert oq.brightness_class in ("very_dark", "dark")
    assert eq.mean_luminance > oq.mean_luminance + 25.0
    assert "adaptive_gamma" in result.metadata.applied_algorithms
    assert "clahe_lab" in result.metadata.applied_algorithms


def test_adaptive_mode_skips_unnecessary_enhancements_on_clean_balanced_scene() -> None:
    service = PreprocessingService()
    balanced = _make_scene()
    result = service.process_bytes(_encode_jpeg(balanced), mode=ProcessingMode.ADAPTIVE)
    # No brightness or noise enhancement should trigger on clean midtone balanced scene
    assert "adaptive_gamma" not in result.metadata.applied_algorithms
    assert "bilateral_filter" not in result.metadata.applied_algorithms


def test_adaptive_mode_denoises_noisy_image_and_avoids_over_sharpening() -> None:
    rng = np.random.default_rng(99)
    base = _make_scene()
    noisy = np.clip(base.astype(np.float32) + rng.normal(0, 20, base.shape), 0, 255).astype(np.uint8)
    service = PreprocessingService()
    result = service.process_array(noisy, mode=ProcessingMode.ADAPTIVE)

    assert "bilateral_filter" in result.metadata.applied_algorithms
    assert "unsharp_mask" not in result.metadata.applied_algorithms
    assert result.metadata.enhanced_quality.noise_sigma < result.metadata.original_quality.noise_sigma


@pytest.mark.parametrize("fill_value", [0, 255])
def test_pipeline_handles_uniform_black_and_white_images(fill_value: int) -> None:
    service = PreprocessingService()
    uniform = np.full((120, 160, 3), fill_value, dtype=np.uint8)
    for mode in ProcessingMode:
        result = service.process_array(uniform, mode=mode)
        assert result.enhanced_image.shape == (120, 160, 3)
        assert np.isfinite(result.metadata.enhanced_quality.mean_luminance)
        assert np.isfinite(result.metadata.enhanced_quality.sharpness_laplacian_var)


def test_pipeline_rejects_empty_and_corrupted_inputs() -> None:
    service = PreprocessingService()
    with pytest.raises(EmptyImageError):
        service.process_bytes(b"")
    with pytest.raises(CorruptedImageError):
        service.process_bytes(b"not an image")
    with pytest.raises(PreprocessingError):
        service.process_array(np.zeros((10, 10), dtype=np.uint8))  # 2D instead of 3D BGR


def test_metadata_is_json_serializable() -> None:
    service = PreprocessingService()
    result = service.process_array(_make_scene(), mode=ProcessingMode.ADAPTIVE)
    payload = result.to_metadata_dict(include_histograms=True)
    assert isinstance(payload, dict)
    assert payload["selected_mode"] == "adaptive"
    assert "original_quality" in payload and "enhanced_quality" in payload
