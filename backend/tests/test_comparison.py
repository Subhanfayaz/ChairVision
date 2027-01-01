"""Unit tests for Original vs. DIP-Enhanced ComparisonService."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app.core.config import DevicePreference, ProcessingMode
from app.schemas.detection import DetectionConfig
from app.services.comparison_service import ComparisonService
from app.services.detection_service import DetectionService
from app.services.model_service import ModelService


class _LuminanceAwareFakeModel:
    """Returns more detections when brightness exceeds 90 (for deterministic comparison test)."""

    names = {56: "chair"}

    def predict(self, source, **_kwargs):
        mean_lum = float(source.mean())
        if mean_lum > 90.0:
            xyxy = np.array([[20, 20, 100, 120], [140, 20, 220, 120]], dtype=np.float32)
            conf = np.array([0.85, 0.75], dtype=np.float32)
            cls = np.array([56, 56], dtype=np.float32)
        else:
            xyxy = np.array([[20, 20, 100, 120]], dtype=np.float32)
            conf = np.array([0.60], dtype=np.float32)
            cls = np.array([56], dtype=np.float32)
        return [SimpleNamespace(boxes=SimpleNamespace(xyxy=xyxy, conf=conf, cls=cls))]


def test_comparison_service_counts_confidence_timings_and_json(tmp_path: Path) -> None:
    weights = tmp_path / "yolo11n.pt"
    weights.write_bytes(b"stub")
    ms = ModelService(weights_path=weights, model_factory=lambda _p: _LuminanceAwareFakeModel())
    det_svc = DetectionService(model_service=ms)
    comp_svc = ComparisonService(detection_service=det_svc)

    # Dark image -> LOW_LIGHT lifts mean luminance > 90
    dark = np.full((240, 320, 3), 38, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(dark).save(buf, format="JPEG", quality=95)

    cfg = DetectionConfig(device=DevicePreference.CPU, processing_mode=ProcessingMode.LOW_LIGHT)
    out = comp_svc.compare_bytes(buf.getvalue(), detection_config=cfg)
    m = out.metadata

    assert m.original_count == 1
    assert m.enhanced_count == 2
    assert m.count_difference == 1
    assert m.original_mean_confidence == 0.60
    assert m.enhanced_mean_confidence == 0.80
    assert pytest.approx(m.mean_confidence_difference, abs=1e-6) == 0.20
    assert m.dip_preprocessing_time_ms >= 0.0
    assert m.original_inference_time_ms >= 0.0
    assert m.enhanced_inference_time_ms >= 0.0
    assert m.total_processing_time_ms >= 0.0
    assert isinstance(out.to_metadata_dict(), dict)
    assert out.comparison_image.ndim == 3 and out.comparison_image.dtype == np.uint8
