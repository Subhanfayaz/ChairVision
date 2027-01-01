"""Phase 7B regression tests for refined duplicate suppression, fusion, and AUTO."""

from __future__ import annotations

from types import SimpleNamespace
from typing import List

import numpy as np
import pytest

from app.core.config import (
    DetectionProfile,
    DetectionStrategy,
    DevicePreference,
    ProcessingMode,
)
from app.schemas.detection import DetectionConfig
from app.services.detection_service import DetectionService
from app.services.profile_service import ProfileDetectionService
from app.services.tiling_service import (
    TaggedDetection,
    TiledDetectionService,
    fuse_and_suppress_duplicates,
    generate_tiles,
)
from app.utils.bounding_boxes import (
    compute_area_ratio,
    compute_aspect_similarity,
    compute_ios,
    compute_normalized_center_distance,
)
from app.utils.chair_counter import RawChairDetection, count_and_number_chairs
from app.utils.evaluation import evaluate_dataset_counts


def _td(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    conf: float,
    *,
    source: str = "tile",
    tile_index: int | None = 0,
    touches: bool = False,
) -> TaggedDetection:
    return TaggedDetection(
        raw=RawChairDetection(56, "chair", conf, x1, y1, x2, y2),
        source=source,
        tile_index=tile_index,
        touches_internal_edge=touches,
    )


def test_geometry_metrics_exact_values() -> None:
    a = (0.0, 0.0, 100.0, 100.0)
    b = (25.0, 25.0, 75.0, 75.0)
    assert compute_ios(a, b) == pytest.approx(1.0)
    assert compute_area_ratio(a, b) == pytest.approx(0.25)
    assert compute_aspect_similarity(a, b) == pytest.approx(1.0)
    assert compute_normalized_center_distance(a, b) == pytest.approx(0.0)
    assert compute_ios(a, (200.0, 200.0, 300.0, 300.0)) == pytest.approx(0.0)


def test_overlapping_tile_duplicates_suppressed() -> None:
    cands = [
        _td(100, 100, 200, 220, 0.82, source="tile", tile_index=0),
        _td(104, 102, 202, 222, 0.76, source="tile", tile_index=1),
    ]
    res = fuse_and_suppress_duplicates(cands)
    assert len(res.kept) == 1
    assert res.suppressed_count == 1
    assert res.suppressed[0].suppression_reason == "iou_dup"
    assert res.kept[0].confidence == pytest.approx(0.82)


def test_cross_source_offset_duplicate_suppressed() -> None:
    # Slightly shifted global vs tile box (IoU ~ 0.43 < 0.50, same scale/aspect, close centers)
    g = _td(100, 100, 200, 220, 0.80, source="global", tile_index=None)
    t = _td(125, 118, 225, 238, 0.74, source="tile", tile_index=1)
    res = fuse_and_suppress_duplicates([g, t])
    assert len(res.kept) == 1
    assert res.suppressed[0].suppression_reason == "cross_source_offset_dup"


def test_adjacent_overlapping_distinct_chairs_preserved() -> None:
    # Two distinct side-by-side chairs with modest overlap (IoU < 0.35, distinct centers)
    c1 = _td(100, 100, 220, 260, 0.84, source="tile", tile_index=0)
    c2 = _td(185, 105, 305, 265, 0.81, source="tile", tile_index=0)
    res = fuse_and_suppress_duplicates([c1, c2])
    assert len(res.kept) == 2
    assert res.suppressed_count == 0


def test_foreground_and_background_chairs_preserved() -> None:
    # Large foreground chair and smaller background chair peeking over the backrest
    fg = _td(100, 200, 300, 480, 0.88, source="global", tile_index=None)
    bg = _td(150, 110, 230, 220, 0.75, source="tile", tile_index=2)
    res = fuse_and_suppress_duplicates([fg, bg], enable_unmatched_tile_guard=True)
    assert len(res.kept) == 2


def test_tile_boundary_fragment_suppressed_but_valid_border_chair_kept() -> None:
    full_chair = _td(580, 100, 720, 280, 0.80, source="tile", tile_index=1, touches=False)
    frag = _td(582, 105, 640, 275, 0.83, source="tile", tile_index=0, touches=True)
    border_chair = _td(4, 100, 110, 270, 0.78, source="tile", tile_index=0, touches=False)
    res = fuse_and_suppress_duplicates([full_chair, frag, border_chair])
    assert len(res.kept) == 2
    reasons = [s.suppression_reason for s in res.suppressed]
    assert "boundary_fragment" in reasons


def test_partially_contained_nested_fragment_suppressed() -> None:
    parent = _td(100, 100, 300, 360, 0.86, source="global", tile_index=None)
    tablet_frag = _td(180, 190, 280, 260, 0.55, source="tile", tile_index=1)
    res = fuse_and_suppress_duplicates([parent, tablet_frag])
    assert len(res.kept) == 1
    assert res.suppressed[0].suppression_reason == "containment_dup"


def test_unmatched_tile_guard_filters_low_conf_keeps_valid_small_chair() -> None:
    g = _td(100, 100, 220, 260, 0.82, source="global", tile_index=None)
    spurious_tablet = _td(420, 400, 480, 450, 0.22, source="tile", tile_index=1, touches=False)
    edge_frag = _td(590, 400, 640, 460, 0.38, source="tile", tile_index=1, touches=True)
    real_small_chair = _td(720, 140, 770, 210, 0.44, source="tile", tile_index=2, touches=False)

    res = fuse_and_suppress_duplicates(
        [g, spurious_tablet, edge_frag, real_small_chair],
        enable_unmatched_tile_guard=True,
        unmatched_tile_min_confidence=0.35,
        unmatched_edge_min_confidence=0.42,
    )
    assert len(res.kept) == 2
    assert res.suppression_reasons["unmatched_tile_low_conf"] == 1
    assert res.suppression_reasons["unmatched_edge_low_conf"] == 1


def test_unmatched_tile_guard_stays_active_when_global_returns_zero() -> None:
    # Empty corridor where global returned 0 chairs and tiles hallucinated low-conf frames.
    fp_interior = _td(100, 100, 160, 180, 0.31, source="tile", tile_index=0, touches=False)
    fp_edge = _td(580, 100, 640, 180, 0.39, source="tile", tile_index=0, touches=True)
    real_strong = _td(300, 200, 360, 280, 0.55, source="tile", tile_index=1, touches=False)

    res = fuse_and_suppress_duplicates(
        [fp_interior, fp_edge, real_strong],
        enable_unmatched_tile_guard=True,
        global_pass_ran=True,
        unmatched_tile_min_confidence=0.35,
        unmatched_edge_min_confidence=0.42,
    )
    assert len(res.kept) == 1
    assert res.kept[0].confidence == pytest.approx(0.55)
    assert res.suppression_reasons["unmatched_tile_low_conf"] == 1
    assert res.suppression_reasons["unmatched_edge_low_conf"] == 1


def test_no_transitive_merging_chain() -> None:
    # A overlaps B strongly? Keep modest overlaps so A stays, B suppressed/kept, C never merged into A.
    a = _td(0, 0, 100, 100, 0.90, source="tile", tile_index=0)
    b = _td(40, 0, 140, 100, 0.70, source="tile", tile_index=1)  # IoU w/ A = 60/140 = 0.429
    c = _td(80, 0, 180, 100, 0.65, source="tile", tile_index=2)  # IoU w/ A = 20/180 = 0.111
    res = fuse_and_suppress_duplicates([a, b, c], dup_iou_threshold=0.50, offset_dup_iou_threshold=0.60)
    assert len(res.kept) == 3


def test_fusion_is_deterministic_under_permutation() -> None:
    items = [
        _td(100, 100, 200, 220, 0.80, source="global", tile_index=None),
        _td(102, 101, 202, 221, 0.77, source="tile", tile_index=0),
        _td(300, 150, 420, 310, 0.72, source="tile", tile_index=1),
        _td(300, 150, 420, 310, 0.72, source="tile", tile_index=2),
    ]
    r1 = fuse_and_suppress_duplicates(items)
    r2 = fuse_and_suppress_duplicates(list(reversed(items)))
    assert [(k.x1, k.y1, k.x2, k.y2, k.confidence) for k in r1.kept] == [
        (k.x1, k.y1, k.x2, k.y2, k.confidence) for k in r2.kept
    ]


def test_empty_detections_and_unique_chair_ids() -> None:
    empty = fuse_and_suppress_duplicates([])
    assert empty.kept == [] and empty.suppressed_count == 0
    summary = count_and_number_chairs(
        [
            RawChairDetection(56, "chair", 0.9, 10, 10, 50, 60),
            RawChairDetection(56, "chair", 0.8, 100, 12, 150, 62),
            RawChairDetection(56, "chair", 0.7, 10, 140, 50, 190),
        ],
        image_width=640,
        image_height=480,
    )
    assert summary.total_chairs == len(summary.detections) == 3
    ids = [d.chair_id for d in summary.detections]
    assert len(set(ids)) == 3


def test_max_tile_limit_warning_and_coord_mapping() -> None:
    tiles, hit = generate_tiles(4000, 3000, tile_size=640, overlap_x=0.2, overlap_y=0.2, max_tiles=4)
    assert hit is True
    assert len(tiles) == 4


def test_auto_profile_fixes_dense_small_image_and_skips_empty_and_no_double_probe() -> None:
    calls: List[int] = []

    class _FakeModel:
        names = {56: "chair"}

        def __init__(self, boxes_by_imgsz):
            self.boxes_by_imgsz = boxes_by_imgsz

        def predict(self, source, classes, conf, iou, imgsz, max_det, device, verbose):
            calls.append(imgsz)
            pts = self.boxes_by_imgsz.get(imgsz, [])
            if not pts:
                return [SimpleNamespace(boxes=SimpleNamespace(xyxy=np.zeros((0, 4)), conf=np.zeros((0,)), cls=np.zeros((0,))))]
            xyxy = np.array([p[:4] for p in pts], dtype=np.float32)
            confs = np.array([p[4] for p in pts], dtype=np.float32)
            clss = np.full((len(pts),), 56.0, dtype=np.float32)
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=xyxy, conf=confs, cls=clss))]

    # 1) Dense 720x480 bright image with 9 boxes -> MUST escalate to global 960 (old bug kept 640!)
    nine_boxes = [(i * 70, 50, i * 70 + 60, 180, 0.70) for i in range(9)]
    from app.services.model_service import ModelService

    ms1 = ModelService(model_factory=lambda _: _FakeModel({640: nine_boxes, 960: nine_boxes}))
    ds1 = DetectionService(model_service=ms1)
    ps1 = ProfileDetectionService(detection_service=ds1)
    img_720 = np.full((480, 720, 3), 180, dtype=np.uint8)
    r1 = ps1.detect_with_profile(img_720, profile=DetectionProfile.AUTO, annotate=True)
    assert r1.actual_imgsz == 960
    assert r1.selected_strategy == DetectionStrategy.GLOBAL

    # 2) Negative image (0 detections) -> MUST stay at 640 and NOT invoke inference twice!
    calls.clear()
    ms2 = ModelService(model_factory=lambda _: _FakeModel({640: []}))
    ds2 = DetectionService(model_service=ms2)
    ps2 = ProfileDetectionService(detection_service=ds2)
    r2 = ps2.detect_with_profile(img_720, profile=DetectionProfile.AUTO, annotate=True)
    assert r2.actual_imgsz == 640
    assert r2.output.metadata.total_chairs == 0
    assert calls == [640]  # single inference even with annotate=True!


def test_extended_evaluation_count_metrics() -> None:
    agg = evaluate_dataset_counts(
        [
            (0, 0, "verified"),
            (0, 2, "verified"),
            (5, 4, "verified"),
            (10, 99, "unverified"),
        ]
    )
    assert agg.evaluated_images == 3
    assert agg.skipped_unverified == 1
    assert agg.mean_signed_error == pytest.approx((0 + 2 - 1) / 3.0, abs=1e-4)
    assert agg.overcount_rate == pytest.approx(1.0 / 3.0, abs=1e-4)
    assert agg.undercount_rate == pytest.approx(1.0 / 3.0, abs=1e-4)
    assert agg.exact_match_rate == pytest.approx(1.0 / 3.0, abs=1e-4)
