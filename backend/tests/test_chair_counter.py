"""Unit tests for deterministic chair counting, ordering, and confidence stats."""

from __future__ import annotations

import pytest

from app.utils.chair_counter import RawChairDetection, count_and_number_chairs


def _det(x1: float, y1: float, x2: float, y2: float, conf: float) -> RawChairDetection:
    return RawChairDetection(
        class_id=56, class_name="chair", confidence=conf, x1=x1, y1=y1, x2=x2, y2=y2
    )


def test_empty_detections_return_zero_and_null_stats() -> None:
    summary = count_and_number_chairs([], image_width=640, image_height=480)
    assert summary.total_chairs == 0
    assert summary.min_confidence is None
    assert summary.max_confidence is None
    assert summary.mean_confidence is None
    assert summary.detections == []


def test_deterministic_row_major_ordering_and_stats() -> None:
    # Two rows with slight vertical jitter inside the same row
    raw = [
        _det(300, 210, 380, 310, 0.70),  # row 2, right
        _det(250, 25, 330, 125, 0.90),   # row 1, right
        _det(40, 200, 120, 300, 0.60),   # row 2, left
        _det(30, 30, 110, 130, 0.80),    # row 1, left
    ]
    summary = count_and_number_chairs(raw, image_width=640, image_height=480)
    assert summary.total_chairs == 4
    assert [d.chair_number for d in summary.detections] == [1, 2, 3, 4]
    assert [d.chair_id for d in summary.detections] == [
        "chair_01", "chair_02", "chair_03", "chair_04"
    ]
    assert [d.confidence for d in summary.detections] == [0.80, 0.90, 0.60, 0.70]
    assert summary.min_confidence == 0.60
    assert summary.max_confidence == 0.90
    assert pytest.approx(summary.mean_confidence, abs=1e-6) == 0.75
    for d in summary.detections:
        assert 0.0 <= d.normalized_bbox.x1 <= d.normalized_bbox.x2 <= 1.0
        assert 0.0 <= d.normalized_bbox.y1 <= d.normalized_bbox.y2 <= 1.0
