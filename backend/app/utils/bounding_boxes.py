"""Reusable bounding-box geometry, validation, clipping, and NMS utilities.

Mathematical formula — Intersection over Union (IoU):
    IoU(A, B) = area(A ∩ B) / area(A ∪ B)
              = inter / (area(A) + area(B) - inter)
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

from app.schemas.detection import NormalizedBBoxSchema
from app.schemas.preprocessing import CoordinateTransformSchema

BBoxXYXY = Tuple[float, float, float, float]


def is_finite_bbox(bbox: Sequence[float]) -> bool:
    """Return True iff bbox has exactly 4 finite numeric coordinates."""
    if len(bbox) != 4:
        return False
    return all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in bbox)


def is_valid_bbox(
    bbox: Sequence[float],
    *,
    min_side_px: float = 2.0,
) -> bool:
    """Check whether an (x1, y1, x2, y2) box is finite and non-degenerate."""
    if not is_finite_bbox(bbox):
        return False
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if x2 <= x1 or y2 <= y1:
        return False
    return (x2 - x1) >= min_side_px and (y2 - y1) >= min_side_px


def clip_bbox(
    bbox: Sequence[float],
    image_width: int,
    image_height: int,
    *,
    min_side_px: float = 2.0,
) -> Optional[BBoxXYXY]:
    """Clip an (x1, y1, x2, y2) box to [0, width] x [0, height].

    Returns ``None`` if the box is non-finite or becomes degenerate after clipping.
    """
    if image_width <= 0 or image_height <= 0 or not is_finite_bbox(bbox):
        return None
    x1, y1, x2, y2 = (float(v) for v in bbox)
    cx1 = min(max(x1, 0.0), float(image_width))
    cy1 = min(max(y1, 0.0), float(image_height))
    cx2 = min(max(x2, 0.0), float(image_width))
    cy2 = min(max(y2, 0.0), float(image_height))
    clipped = (cx1, cy1, cx2, cy2)
    return clipped if is_valid_bbox(clipped, min_side_px=min_side_px) else None


def bbox_area(bbox: Sequence[float]) -> float:
    """Return non-negative area of an (x1, y1, x2, y2) bounding box."""
    if not is_finite_bbox(bbox):
        return 0.0
    x1, y1, x2, y2 = (float(v) for v in bbox)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection over Union (IoU) in [0.0, 1.0] for two xyxy boxes."""
    if not is_finite_bbox(box_a) or not is_finite_bbox(box_b):
        return 0.0
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)

    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return 0.0

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(min(max(inter / union, 0.0), 1.0))


def compute_ios(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection over Smaller Area (IoS) in [0.0, 1.0].

    Formula:
        IoS(A, B) = area(A ∩ B) / min(area(A), area(B))
    """
    if not is_finite_bbox(box_a) or not is_finite_bbox(box_b):
        return 0.0
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return 0.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    min_area = min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1))
    if min_area <= 0.0:
        return 0.0
    return float(min(max(inter / min_area, 0.0), 1.0))


def compute_normalized_center_distance(
    box_a: Sequence[float], box_b: Sequence[float]
) -> float:
    """Euclidean distance between box centers normalized by geometric-mean diagonal."""
    if not is_finite_bbox(box_a) or not is_finite_bbox(box_b):
        return float("inf")
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    acx, acy = (ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0
    bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
    diag_a = math.hypot(max(0.0, ax2 - ax1), max(0.0, ay2 - ay1))
    diag_b = math.hypot(max(0.0, bx2 - bx1), max(0.0, by2 - by1))
    denom = max(math.sqrt(max(diag_a * diag_b, 0.0)), 1.0)
    return float(math.hypot(acx - bcx, acy - bcy) / denom)


def compute_area_ratio(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Return min(area(A), area(B)) / max(area(A), area(B)) in [0.0, 1.0]."""
    area_a = bbox_area(box_a)
    area_b = bbox_area(box_b)
    max_area = max(area_a, area_b)
    if max_area <= 0.0:
        return 0.0
    return float(min(area_a, area_b) / max_area)


def compute_aspect_similarity(
    box_a: Sequence[float], box_b: Sequence[float]
) -> float:
    """Return min(ar_A, ar_B) / max(ar_A, ar_B) in [0.0, 1.0] where ar = w / h."""
    if not is_finite_bbox(box_a) or not is_finite_bbox(box_b):
        return 0.0
    wa = max(float(box_a[2]) - float(box_a[0]), 0.0)
    ha = max(float(box_a[3]) - float(box_a[1]), 0.0)
    wb = max(float(box_b[2]) - float(box_b[0]), 0.0)
    hb = max(float(box_b[3]) - float(box_b[1]), 0.0)
    if wa <= 0.0 or ha <= 0.0 or wb <= 0.0 or hb <= 0.0:
        return 0.0
    ra = wa / ha
    rb = wb / hb
    return float(min(ra, rb) / max(ra, rb))


def normalize_bbox(
    bbox: Sequence[float],
    image_width: int,
    image_height: int,
) -> NormalizedBBoxSchema:
    """Convert absolute xyxy coordinates into [0, 1] normalized coordinates."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive for normalization.")
    x1, y1, x2, y2 = (float(v) for v in bbox)
    nx1 = min(max(x1 / image_width, 0.0), 1.0)
    ny1 = min(max(y1 / image_height, 0.0), 1.0)
    nx2 = min(max(x2 / image_width, 0.0), 1.0)
    ny2 = min(max(y2 / image_height, 0.0), 1.0)
    nw = max(0.0, nx2 - nx1)
    nh = max(0.0, ny2 - ny1)
    return NormalizedBBoxSchema(
        x1=round(nx1, 6),
        y1=round(ny1, 6),
        x2=round(nx2, 6),
        y2=round(ny2, 6),
        width=round(nw, 6),
        height=round(nh, 6),
        center_x=round(nx1 + nw / 2.0, 6),
        center_y=round(ny1 + nh / 2.0, 6),
    )


def map_bbox_to_original(
    bbox: Sequence[float],
    transform: CoordinateTransformSchema,
    *,
    min_side_px: float = 2.0,
) -> Optional[BBoxXYXY]:
    """Map an xyxy box from processed coordinates back to original normalized space."""
    if not is_finite_bbox(bbox):
        return None
    mapped = transform.map_bbox_to_original(
        float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    )
    return clip_bbox(
        mapped,
        transform.original_width,
        transform.original_height,
        min_side_px=min_side_px,
    )


def suppress_duplicate_boxes(
    boxes: Sequence[Sequence[float]],
    scores: Sequence[float],
    iou_threshold: float = 0.55,
    *,
    min_side_px: float = 2.0,
) -> List[int]:
    """Greedy class-agnostic NMS for duplicate suppression (e.g., future tiled inference).

    NOTE: Standard single-frame YOLO11 inference already runs Ultralytics built-in
    NMS. Do NOT apply this redundantly during normal single-frame detection.

    Returns:
        Indices of kept boxes ordered by descending confidence.
    """
    if len(boxes) != len(scores):
        raise ValueError("boxes and scores must have the same length.")
    if not (0.0 < iou_threshold <= 1.0):
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold}.")

    valid_candidates = [
        (i, float(scores[i]))
        for i in range(len(boxes))
        if is_valid_bbox(boxes[i], min_side_px=min_side_px)
        and isinstance(scores[i], (int, float))
        and math.isfinite(float(scores[i]))
    ]
    valid_candidates.sort(key=lambda item: item[1], reverse=True)

    kept: List[int] = []
    for idx, _score in valid_candidates:
        box = boxes[idx]
        if all(compute_iou(box, boxes[k]) < iou_threshold for k in kept):
            kept.append(idx)
    return kept
