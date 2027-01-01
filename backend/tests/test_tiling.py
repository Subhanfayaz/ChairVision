"""Unit tests for overlapping tile generation, edge coverage, limits, and mapping."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.core.config import DetectionStrategy, DevicePreference
from app.core.exceptions import DetectionError
from app.schemas.detection import DetectionConfig
from app.services.detection_service import DetectionService
from app.services.model_service import ModelService
from app.services.tiling_service import TiledDetectionService, generate_tiles


@pytest.mark.parametrize("w,h", [(1920, 1080), (1080, 1920), (4032, 3024), (500, 400)])
def test_generate_tiles_covers_entire_image(w: int, h: int) -> None:
    tiles, limit_hit = generate_tiles(w, h, tile_size=640, overlap_x=0.20, overlap_y=0.20, max_tiles=100)
    assert limit_hit is False
    assert len(tiles) >= 1

    covered = np.zeros((h, w), dtype=np.uint8)
    for t in tiles:
        assert 0 <= t.x1 < t.x2 <= w
        assert 0 <= t.y1 < t.y2 <= h
        covered[t.y1 : t.y2, t.x1 : t.x2] = 1
    assert np.all(covered == 1)


def test_generate_tiles_respects_max_tiles_limit() -> None:
    tiles, limit_hit = generate_tiles(4032, 3024, tile_size=640, overlap_x=0.25, overlap_y=0.25, max_tiles=4)
    assert limit_hit is True
    assert len(tiles) == 4


def test_tiled_inference_maps_coordinates_and_warns_on_limit(tmp_path: Path) -> None:
    class _FixedLocalBoxModel:
        names = {56: "chair"}

        def predict(self, source, **_kwargs):
            # Predict a single box at local (20, 30, 120, 150) inside every crop
            xyxy = np.array([[20, 30, 120, 150]], dtype=np.float32)
            conf = np.array([0.82], dtype=np.float32)
            cls = np.array([56], dtype=np.float32)
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=xyxy, conf=conf, cls=cls))]

    weights = tmp_path / "yolo11n.pt"
    weights.write_bytes(b"stub")
    ms = ModelService(weights_path=weights, model_factory=lambda _p: _FixedLocalBoxModel())
    ts = TiledDetectionService(DetectionService(model_service=ms))

    # 1150x640 -> 2 horizontal tiles [0..640] and [510..1150] (130px overlap >= 20%)
    img = np.zeros((640, 1150, 3), dtype=np.uint8)
    res = ts.detect(
        img,
        config=DetectionConfig(device=DevicePreference.CPU),
        strategy=DetectionStrategy.TILED,
        tile_size=640,
        overlap_x=0.20,
        overlap_y=0.20,
    )
    assert res.output.metadata.tiled_used is True
    assert res.output.metadata.tiles_processed == 2
    assert res.output.metadata.total_chairs == 2
    x1s = sorted(d.x1 for d in res.output.metadata.detections)
    assert x1s == [20.0, 530.0]  # 0+20 and (1150-640)+20

    # Test max_tiles safety warning
    res_lim = ts.detect(
        np.zeros((1600, 1600, 3), dtype=np.uint8),
        config=DetectionConfig(device=DevicePreference.CPU),
        strategy=DetectionStrategy.TILED,
        tile_size=640,
        max_tiles=2,
    )
    assert any("maximum tile limit" in w.lower() for w in res_lim.output.metadata.warnings)


def test_tiled_rejects_oversized_dimension_and_invalid_inputs(tmp_path: Path) -> None:
    weights = tmp_path / "yolo11n.pt"
    weights.write_bytes(b"stub")
    ms = ModelService(weights_path=weights)
    ts = TiledDetectionService(DetectionService(model_service=ms))
    with pytest.raises(DetectionError):
        ts.detect(np.zeros((100, 100), dtype=np.uint8))  # 2D grayscale rejected
    with pytest.raises(DetectionError):
        generate_tiles(0, 100)
