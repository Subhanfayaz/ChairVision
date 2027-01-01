"""Unit tests for DetectionService (mocked) plus real YOLO11n smoke test."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.core.config import DEFAULT_WEIGHTS_PATH, DevicePreference
from app.core.exceptions import DetectionError
from app.schemas.detection import DetectionConfig
from app.schemas.preprocessing import CoordinateTransformSchema
from app.services.detection_service import DetectionService
from app.services.model_service import ModelService


class _ScriptedModel:
    names = {0: "person", 56: "chair"}

    def __init__(self, boxes_xyxy, confs, classes) -> None:
        self._xyxy = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        self._conf = np.asarray(confs, dtype=np.float32)
        self._cls = np.asarray(classes, dtype=np.float32)

    def predict(self, **_kwargs):
        boxes = SimpleNamespace(xyxy=self._xyxy, conf=self._conf, cls=self._cls)
        return [SimpleNamespace(boxes=boxes)]


def _service_with_model(tmp_path: Path, model: _ScriptedModel) -> DetectionService:
    weights = tmp_path / "yolo11n.pt"
    weights.write_bytes(b"stub")
    ms = ModelService(weights_path=weights, model_factory=lambda _p: model)
    return DetectionService(model_service=ms)


def test_chair_filtering_invalid_rejection_clipping_and_mapping(tmp_path: Path) -> None:
    model = _ScriptedModel(
        boxes_xyxy=[
            [-5, 10, 100, 110],      # valid chair, clipped to x1=0
            [150, 20, 250, 120],     # person (class 0) -> MUST be filtered out
            [200, 20, 260, 80],      # low conf (0.10 < 0.25) -> filtered out
            [math.nan, 0, 50, 50],   # non-finite -> rejected
            [300, 100, 300, 200],    # zero-width degenerate -> rejected
            [200, 100, 300, 220],    # valid chair
        ],
        confs=[0.91, 0.99, 0.10, 0.80, 0.85, 0.72],
        classes=[56, 0, 56, 56, 56, 56],
    )
    svc = _service_with_model(tmp_path, model)
    img_small = np.zeros((300, 400, 3), dtype=np.uint8)
    orig_big = np.zeros((600, 800, 3), dtype=np.uint8)
    ct = CoordinateTransformSchema(
        original_width=800,
        original_height=600,
        processed_width=400,
        processed_height=300,
        scale_x=0.5,
        scale_y=0.5,
        inverse_scale_x=2.0,
        inverse_scale_y=2.0,
        resized=True,
    )
    cfg = DetectionConfig(confidence_threshold=0.25, device=DevicePreference.CPU)
    out = svc.detect_image(
        img_small, config=cfg, coordinate_transform=ct, annotation_base_image=orig_big
    )

    m = out.metadata
    assert m.total_chairs == 2
    assert m.rejected_invalid_detections == 2
    assert (m.image_dimensions.width, m.image_dimensions.height) == (800, 600)
    # First box was clipped to x1=0, x2=100 in 400x300 -> 0..200 in 800x600 (no double scaling)
    d1 = m.detections[0]
    assert d1.x1 == 0.0 and d1.x2 == 200.0
    assert d1.y1 == 20.0 and d1.y2 == 220.0
    assert m.min_confidence == 0.72
    assert m.max_confidence == 0.91


def test_max_det_reached_emits_warning(tmp_path: Path) -> None:
    model = _ScriptedModel(
        boxes_xyxy=[[10, 10, 50, 50], [80, 10, 120, 50]],
        confs=[0.9, 0.8],
        classes=[56, 56],
    )
    svc = _service_with_model(tmp_path, model)
    cfg = DetectionConfig(max_det=2, device=DevicePreference.CPU)
    out = svc.detect_image(np.zeros((200, 200, 3), dtype=np.uint8), config=cfg)
    assert out.metadata.max_det_reached is True
    assert any("truncated" in w.lower() for w in out.metadata.warnings)


def test_zero_chairs_and_reject_grayscale_input(tmp_path: Path) -> None:
    model = _ScriptedModel(boxes_xyxy=np.zeros((0, 4)), confs=[], classes=[])
    svc = _service_with_model(tmp_path, model)
    out = svc.detect_image(
        np.zeros((100, 100, 3), dtype=np.uint8),
        config=DetectionConfig(device=DevicePreference.CPU),
    )
    assert out.metadata.total_chairs == 0
    assert out.metadata.mean_confidence is None

    with pytest.raises(DetectionError):
        svc.detect_image(np.zeros((100, 100), dtype=np.uint8))  # grayscale rejected


@pytest.mark.skipif(not DEFAULT_WEIGHTS_PATH.exists(), reason="YOLO11n weights not present")
def test_real_yolo11n_smoke_inference_blank_image() -> None:
    ms = ModelService(weights_path=DEFAULT_WEIGHTS_PATH)
    svc = DetectionService(model_service=ms)
    blank = np.zeros((640, 640, 3), dtype=np.uint8)
    out = svc.detect_image(blank, config=DetectionConfig(device=DevicePreference.CPU))
    assert out.metadata.total_chairs == 0
    assert out.metadata.inference_device == "cpu"
    assert out.metadata.inference_time_ms >= 0.0
