"""Unit tests for thread-safe ModelService using mocks (no network/GPU required)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.core.config import DevicePreference
from app.core.exceptions import DetectionError, ModelLoadError
from app.services.model_service import ModelService


class _FakeModel:
    def __init__(self, names=None, fail_devices=None) -> None:
        self.names = names if names is not None else {0: "person", 56: "chair"}
        self.fail_devices = set(fail_devices or [])
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("device") in self.fail_devices:
            raise RuntimeError(f"Simulated failure on {kwargs['device']}")
        empty_boxes = SimpleNamespace(
            xyxy=np.zeros((0, 4), dtype=np.float32),
            conf=np.zeros((0,), dtype=np.float32),
            cls=np.zeros((0,), dtype=np.float32),
        )
        return [SimpleNamespace(boxes=empty_boxes)]


def _make_weights_file(tmp_path: Path) -> Path:
    weights = tmp_path / "yolo11n.pt"
    weights.write_bytes(b"fake_weights_header")
    return weights


def test_model_loads_once_and_reuses_instance(tmp_path: Path) -> None:
    weights = _make_weights_file(tmp_path)
    load_count = 0

    def factory(_path: str):
        nonlocal load_count
        load_count += 1
        return _FakeModel()

    svc = ModelService(weights_path=weights, model_factory=factory)
    m1 = svc.load()
    m2 = svc.load()
    assert m1 is m2
    assert load_count == 1
    assert svc.chair_class_id == 56
    assert svc.init_time_ms is not None and svc.init_time_ms >= 0.0


def test_missing_weights_raises_model_load_error(tmp_path: Path) -> None:
    svc = ModelService(weights_path=tmp_path / "nonexistent.pt")
    with pytest.raises(ModelLoadError):
        svc.load()


def test_missing_chair_class_metadata_rejected(tmp_path: Path) -> None:
    weights = _make_weights_file(tmp_path)
    svc = ModelService(
        weights_path=weights,
        model_factory=lambda _p: _FakeModel(names={0: "person", 1: "bicycle"}),
    )
    with pytest.raises(ModelLoadError):
        svc.load()


def test_explicit_cpu_selection_and_cold_vs_warm_tracking(tmp_path: Path) -> None:
    weights = _make_weights_file(tmp_path)
    fake = _FakeModel()
    svc = ModelService(weights_path=weights, model_factory=lambda _p: fake)
    img = np.zeros((128, 128, 3), dtype=np.uint8)

    out1 = svc.predict(img, device_preference=DevicePreference.CPU)
    out2 = svc.predict(img, device_preference=DevicePreference.CPU)
    assert out1.actual_device == "cpu"
    assert out1.is_cold_start is True
    assert out2.is_cold_start is False
    assert svc.cold_inference_time_ms is not None
    assert svc.last_warm_inference_time_ms is not None
    assert fake.calls[0]["classes"] == [56]


def test_controlled_mps_to_cpu_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights = _make_weights_file(tmp_path)
    fake = _FakeModel(fail_devices={"mps"})
    svc = ModelService(weights_path=weights, model_factory=lambda _p: fake)
    monkeypatch.setattr("app.services.model_service._is_mps_available", lambda: True)

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    out = svc.predict(img, device_preference=DevicePreference.AUTO)
    assert out.actual_device == "cpu"
    assert out.fallback_used is True
    assert out.warning is not None and "fell back to CPU" in out.warning


def test_mps_requested_when_unavailable_falls_back_to_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = _make_weights_file(tmp_path)
    svc = ModelService(weights_path=weights, model_factory=lambda _p: _FakeModel())
    monkeypatch.setattr("app.services.model_service._is_mps_available", lambda: False)

    out = svc.predict(
        np.zeros((64, 64, 3), dtype=np.uint8),
        device_preference=DevicePreference.MPS,
    )
    assert out.actual_device == "cpu"
    assert out.fallback_used is True


def test_cpu_failure_raises_detection_error(tmp_path: Path) -> None:
    weights = _make_weights_file(tmp_path)
    fake = _FakeModel(fail_devices={"cpu"})
    svc = ModelService(weights_path=weights, model_factory=lambda _p: fake)
    with pytest.raises(DetectionError):
        svc.predict(np.zeros((64, 64, 3), dtype=np.uint8), device_preference=DevicePreference.CPU)
