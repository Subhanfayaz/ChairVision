"""Unit tests for the OpenCV annotation and side-by-side comparison renderer."""

from __future__ import annotations

import numpy as np
import pytest

from app.utils.chair_counter import RawChairDetection, count_and_number_chairs
from app.utils.visualization import (
    annotate_chair_detections,
    build_side_by_side_comparison,
)


@pytest.mark.parametrize("shape", [(480, 640, 3), (800, 500, 3)])  # landscape & portrait
def test_annotate_preserves_original_and_handles_zero_chairs(shape) -> None:
    img = np.full(shape, (90, 110, 130), dtype=np.uint8)
    snapshot = img.copy()

    annotated = annotate_chair_detections(img, [], title_prefix="TEST", show_banner=True)
    assert np.array_equal(img, snapshot)  # original immutable
    assert annotated.dtype == np.uint8
    assert annotated.shape[1] == shape[1]
    assert annotated.shape[0] > shape[0]  # banner added above image


def test_annotate_multiple_chairs_and_edge_boundary_labels() -> None:
    img = np.full((300, 400, 3), 80, dtype=np.uint8)
    raw = [
        RawChairDetection(56, "chair", 0.94, 0, 0, 80, 90),        # top-left edge
        RawChairDetection(56, "chair", 0.87, 320, 210, 399, 299),  # bottom-right edge
        RawChairDetection(56, "chair", 0.72, 10, 5, 95, 95),       # overlapping label test
    ]
    summary = count_and_number_chairs(raw, 400, 300)
    annotated = annotate_chair_detections(img, summary.detections, show_banner=False)
    assert annotated.shape == img.shape
    assert annotated.dtype == np.uint8
    # Annotated copy must differ from blank input where boxes/labels were drawn
    assert not np.array_equal(annotated, img)


def test_side_by_side_comparison_combines_images() -> None:
    left = np.full((300, 400, 3), 60, dtype=np.uint8)
    right = np.full((350, 400, 3), 90, dtype=np.uint8)
    comp = build_side_by_side_comparison(left, right, summary_text="Test comparison")
    assert comp.dtype == np.uint8
    assert comp.shape[1] > 400 * 2
    assert comp.shape[0] > 350
