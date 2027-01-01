"""Unit tests for bounding-box geometry, validation, clipping, and duplicate NMS."""

from __future__ import annotations

import math

import pytest

from app.utils.bounding_boxes import (
    clip_bbox,
    compute_iou,
    is_valid_bbox,
    normalize_bbox,
    suppress_duplicate_boxes,
)


def test_iou_identical_and_disjoint_and_partial_and_nested() -> None:
    assert pytest.approx(compute_iou((10, 10, 50, 50), (10, 10, 50, 50)), abs=1e-6) == 1.0
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    # Partial overlap: [0,10]x[0,10] and [5,15]x[0,10] -> inter=50, union=150
    assert pytest.approx(compute_iou((0, 0, 10, 10), (5, 0, 15, 10)), abs=1e-6) == (50.0 / 150.0)
    # Nested: [0,100]x[0,100] and [25,75]x[25,75] -> inter=2500, union=10000
    assert pytest.approx(compute_iou((0, 0, 100, 100), (25, 25, 75, 75)), abs=1e-6) == 0.25


def test_invalid_boxes_rejected() -> None:
    assert is_valid_bbox((10, 10, 10, 50)) is False
    assert is_valid_bbox((50, 10, 10, 50)) is False
    assert is_valid_bbox((math.nan, 0, 10, 10)) is False
    assert is_valid_bbox((0, 0, 1, 10), min_side_px=2.0) is False
    assert compute_iou((math.inf, 0, 10, 10), (0, 0, 10, 10)) == 0.0


def test_clip_bbox_bounds_and_degenerate_after_clip() -> None:
    assert clip_bbox((-10, -5, 120, 80), 100, 60) == (0.0, 0.0, 100.0, 60.0)
    assert clip_bbox((110, 10, 150, 50), 100, 60) is None


def test_normalize_bbox_range() -> None:
    nb = normalize_bbox((100, 50, 300, 250), image_width=400, image_height=500)
    assert nb.x1 == 0.25 and nb.x2 == 0.75
    assert nb.y1 == 0.10 and nb.y2 == 0.50
    assert nb.width == 0.50 and nb.height == 0.40
    assert nb.center_x == 0.50 and nb.center_y == 0.30


def test_suppress_duplicate_boxes_keeps_nearby_chairs_and_drops_duplicates() -> None:
    boxes = [
        (10, 10, 110, 110),  # chair A (high conf)
        (12, 12, 112, 112),  # near-identical duplicate of A (lower conf)
        (75, 10, 175, 110),  # chair B overlapping A (IoU < 0.55) -> MUST KEEP
        (10, 10, 10, 110),   # invalid zero-width box -> MUST DROP
    ]
    scores = [0.92, 0.65, 0.85, 0.99]
    kept = suppress_duplicate_boxes(boxes, scores, iou_threshold=0.55)
    assert kept == [0, 2]
    assert suppress_duplicate_boxes([], [], iou_threshold=0.55) == []
