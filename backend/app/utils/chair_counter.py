"""Deterministic chair counting, spatial ordering, and confidence statistics.

Ordering strategy (top-to-bottom, left-to-right with row grouping):
1. Compute each bounding box's vertical center ``center_y`` and height ``h``.
2. Compute reference row height ``median_h`` across all accepted detections.
3. Group detections into horizontal rows where a detection joins the current
   row if ``abs(center_y - row_anchor_y) <= row_tolerance_factor * median_h``.
4. Sort rows top-to-bottom by row anchor ``y`` and sort detections within each
   row left-to-right by ``center_x`` (tie-break: ``x1``, then descending conf).
5. Assign sequential IDs: ``chair_number = 1..N`` and ``chair_id = "chair_01"``
   (zero-padded to at least 2 digits, or wider if N >= 100).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from app.core.config import DetectionDefaults
from app.schemas.detection import ChairDetectionSchema
from app.utils.bounding_boxes import normalize_bbox


@dataclass(frozen=True)
class RawChairDetection:
    """Intermediate validated single-chair detection before numbering."""

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class ChairCountSummary:
    """Ordered detections and exact aggregate confidence statistics."""

    total_chairs: int
    min_confidence: Optional[float]
    max_confidence: Optional[float]
    mean_confidence: Optional[float]
    detections: List[ChairDetectionSchema]


def _median(values: Sequence[float]) -> float:
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[mid]
    return (sorted_vals[mid - 1] + sorted_vals[mid]) / 2.0


def sort_detections_spatially(
    raw_detections: Sequence[RawChairDetection],
    *,
    row_tolerance_factor: float = DetectionDefaults.row_grouping_tolerance_factor,
) -> List[RawChairDetection]:
    """Sort detections deterministically top-to-bottom by row, then left-to-right."""
    if not raw_detections:
        return []

    heights = [max(0.0, d.y2 - d.y1) for d in raw_detections]
    ref_h = max(_median(heights), 1.0)
    row_tol = max(1.0, ref_h * row_tolerance_factor)

    # First sort strictly by vertical center (then horizontal center, then x1).
    by_y = sorted(
        raw_detections,
        key=lambda d: ((d.y1 + d.y2) / 2.0, (d.x1 + d.x2) / 2.0, d.x1, -d.confidence),
    )

    rows: List[Tuple[float, List[RawChairDetection]]] = []
    for det in by_y:
        cy = (det.y1 + det.y2) / 2.0
        if not rows or abs(cy - rows[-1][0]) > row_tol:
            rows.append((cy, [det]))
        else:
            row_anchor, row_items = rows[-1]
            row_items.append(det)
            # Update running mean anchor for stability across slanted rows.
            new_anchor = sum((x.y1 + x.y2) / 2.0 for x in row_items) / len(row_items)
            rows[-1] = (new_anchor, row_items)

    rows.sort(key=lambda r: r[0])
    ordered: List[RawChairDetection] = []
    for _anchor, row_items in rows:
        row_items.sort(key=lambda d: ((d.x1 + d.x2) / 2.0, d.x1, d.y1, -d.confidence))
        ordered.extend(row_items)
    return ordered


def count_and_number_chairs(
    raw_detections: Sequence[RawChairDetection],
    image_width: int,
    image_height: int,
    *,
    row_tolerance_factor: float = DetectionDefaults.row_grouping_tolerance_factor,
) -> ChairCountSummary:
    """Order, number sequentially, normalize boxes, and compute confidence stats."""
    if not raw_detections:
        return ChairCountSummary(
            total_chairs=0,
            min_confidence=None,
            max_confidence=None,
            mean_confidence=None,
            detections=[],
        )

    ordered = sort_detections_spatially(
        raw_detections, row_tolerance_factor=row_tolerance_factor
    )
    pad = max(2, len(str(len(ordered))))
    numbered: List[ChairDetectionSchema] = []
    confidences: List[float] = []

    for idx, det in enumerate(ordered, start=1):
        width = max(0.0, det.x2 - det.x1)
        height = max(0.0, det.y2 - det.y1)
        cx = det.x1 + width / 2.0
        cy = det.y1 + height / 2.0
        conf = float(det.confidence)
        if not math.isfinite(conf):
            continue
        confidences.append(conf)
        numbered.append(
            ChairDetectionSchema(
                chair_id=f"chair_{idx:0{pad}d}",
                chair_number=idx,
                class_id=int(det.class_id),
                class_name=str(det.class_name),
                confidence=round(conf, 6),
                x1=round(float(det.x1), 2),
                y1=round(float(det.y1), 2),
                x2=round(float(det.x2), 2),
                y2=round(float(det.y2), 2),
                width=round(width, 2),
                height=round(height, 2),
                center_x=round(cx, 2),
                center_y=round(cy, 2),
                normalized_bbox=normalize_bbox(
                    (det.x1, det.y1, det.x2, det.y2), image_width, image_height
                ),
            )
        )

    if not numbered:
        return ChairCountSummary(
            total_chairs=0,
            min_confidence=None,
            max_confidence=None,
            mean_confidence=None,
            detections=[],
        )

    return ChairCountSummary(
        total_chairs=len(numbered),
        min_confidence=round(min(confidences), 6),
        max_confidence=round(max(confidences), 6),
        mean_confidence=round(sum(confidences) / len(confidences), 6),
        detections=numbered,
    )
