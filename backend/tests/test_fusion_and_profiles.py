"""Unit tests for detection fusion, duplicate suppression, and detection profiles."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.core.config import DetectionProfile, DetectionStrategy, DevicePreference
from app.services.detection_service import DetectionService
from app.services.model_service import ModelService
from app.services.profile_service import ProfileDetectionService
from app.services.tiling_service import (
    TaggedDetection,
    TiledDetectionService,
    fuse_and_suppress_duplicates,
)
from app.utils.chair_counter import RawChairDetection
from app.utils.visualization import draw_fusion_diagnostic, draw_tile_grid_diagnostic


def _td(x1: float, y1: float, x2: float, y2: float, conf: float, src: str = "tile", edge: bool = False) -> TaggedDetection:
    return TaggedDetection(
        raw=RawChairDetection(56, "chair", conf, x1, y1, x2, y2),
        source=src,
        touches_internal_edge=edge,
    )


def test_fusion_suppresses_duplicates_and_boundary_fragments_but_keeps_separate_chairs() -> None:
    candidates = [
        _td(100, 100, 220, 260, 0.90, src="global", edge=False),     # Full chair A
        _td(104, 102, 222, 258, 0.72, src="tile", edge=False),       # High-IoU duplicate of A
        _td(102, 105, 160, 255, 0.95, src="tile", edge=True),        # Boundary fragment inside A (high conf, touches edge!)
        _td(175, 100, 295, 260, 0.84, src="tile", edge=False),       # Separate overlapping chair B (IoU ~ 0.25) -> MUST KEEP
    ]
    res = fuse_and_suppress_duplicates(candidates, dup_iou_threshold=0.50, boundary_containment_threshold=0.85)
    assert res.pre_fusion_count == 4
    assert res.suppressed_count == 2
    assert len(res.kept) == 2
    x1s = sorted(k.x1 for k in res.kept)
    assert x1s == [100.0, 175.0]


def test_fusion_handles_empty_list() -> None:
    res = fuse_and_suppress_duplicates([])
    assert res.kept == [] and res.suppressed == [] and res.suppressed_count == 0


def test_profiles_fast_balanced_high_accuracy_and_auto_no_zero_escalation(tmp_path: Path) -> None:
    class _CountingModel:
        names = {56: "chair"}

        def __init__(self) -> None:
            self.calls = []

        def predict(self, source, imgsz=640, **_kwargs):
            self.calls.append((source.shape[:2], imgsz))
            # Return 0 chairs for dark blank images, 22 chairs for bright 1920x1080
            if float(source.mean()) > 100.0:
                boxes = [[10 + i * 25, 20, 32 + i * 25, 90] for i in range(22)]
                xyxy = np.array(boxes, dtype=np.float32)
                conf = np.full((22,), 0.70, dtype=np.float32)
                cls = np.full((22,), 56, dtype=np.float32)
            else:
                xyxy = np.zeros((0, 4), dtype=np.float32)
                conf = np.zeros((0,), dtype=np.float32)
                cls = np.zeros((0,), dtype=np.float32)
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=xyxy, conf=conf, cls=cls))]

    fake = _CountingModel()
    weights = tmp_path / "yolo11n.pt"
    weights.write_bytes(b"stub")
    ms = ModelService(weights_path=weights, model_factory=lambda _p: fake)
    det_svc = DetectionService(model_service=ms)
    prof_svc = ProfileDetectionService(detection_service=det_svc)

    empty_img = np.full((640, 800, 3), 50, dtype=np.uint8)
    r_fast = prof_svc.detect_with_profile(empty_img, DetectionProfile.FAST, device=DevicePreference.CPU)
    assert r_fast.actual_imgsz == 640 and r_fast.selected_strategy == DetectionStrategy.GLOBAL

    r_bal = prof_svc.detect_with_profile(empty_img, DetectionProfile.BALANCED, device=DevicePreference.CPU)
    assert r_bal.actual_imgsz == 960 and r_bal.selected_strategy == DetectionStrategy.GLOBAL

    r_ha = prof_svc.detect_with_profile(empty_img, DetectionProfile.HIGH_ACCURACY, device=DevicePreference.CPU)
    assert r_ha.selected_strategy == DetectionStrategy.FUSED and r_ha.tiled_used is True

    # AUTO must NOT escalate on zero-chair image
    r_auto_zero = prof_svc.detect_with_profile(empty_img, DetectionProfile.AUTO, device=DevicePreference.CPU)
    assert r_auto_zero.selected_strategy == DetectionStrategy.GLOBAL
    assert r_auto_zero.actual_imgsz == 640
    assert r_auto_zero.tiled_used is False

    # AUTO SHOULD escalate on dense high-res image (22 probe chairs >= 20, 1920 >= 1600)
    dense_img = np.full((1080, 1920, 3), 140, dtype=np.uint8)
    r_auto_dense = prof_svc.detect_with_profile(dense_img, DetectionProfile.AUTO, device=DevicePreference.CPU)
    assert r_auto_dense.selected_strategy == DetectionStrategy.FUSED
    assert r_auto_dense.tiled_used is True
    assert r_auto_dense.output.metadata.selection_reason is not None


def test_diagnostic_visualizations_preserve_originals() -> None:
    img = np.full((400, 600, 3), 75, dtype=np.uint8)
    snapshot = img.copy()
    tile_obj = SimpleNamespace(index=0, x1=0, y1=0, x2=300, y2=400)
    sup_obj = _td(20, 20, 100, 100, 0.50)

    v_tile = draw_tile_grid_diagnostic(img, [tile_obj], [])
    v_fusion = draw_fusion_diagnostic(img, [], [sup_obj])
    assert np.array_equal(img, snapshot)
    assert v_tile.shape == img.shape
    assert v_fusion.shape[0] > img.shape[0]
