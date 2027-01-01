"""OpenCV visualization engine for annotated detections and comparisons.

Draws crisp green bounding boxes, sequential chair labels with confidence
percentages, readable label backgrounds, and a prominent total count header.
Scales typography and stroke thickness dynamically to handle portrait,
landscape, and high-resolution photographs without mutating input images.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.schemas.detection import ChairDetectionSchema

_BOX_COLOR = (46, 204, 113)  # Crisp emerald green (BGR)
_LABEL_BG_COLOR = (22, 115, 62)  # Darker green background for high contrast
_TEXT_COLOR = (255, 255, 255)
_BANNER_BG_COLOR = (26, 32, 40)
_BANNER_ACCENT_COLOR = (46, 204, 113)


def _compute_style(width: int, height: int) -> Tuple[int, float, int, int]:
    """Compute adaptive (box_thickness, font_scale, font_thickness, pad_px)."""
    ref = max(width, height)
    box_thickness = max(2, int(round(ref / 420.0)))
    font_scale = max(0.42, min(1.35, ref / 1450.0))
    font_thickness = max(1, int(round(font_scale * 1.9)))
    pad_px = max(3, int(round(font_scale * 6.0)))
    return box_thickness, font_scale, font_thickness, pad_px


def _rects_overlap(
    a: Tuple[int, int, int, int],
    b: Tuple[int, int, int, int],
) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1


def _place_label_rect(
    bx1: int,
    by1: int,
    bx2: int,
    by2: int,
    label_w: int,
    label_h: int,
    img_w: int,
    img_h: int,
    occupied: List[Tuple[int, int, int, int]],
    min_y: int = 0,
) -> Tuple[int, int, int, int]:
    """Choose a non-overlapping, in-bounds rectangle for a detection label."""
    candidates = [
        (bx1, by1 - label_h),  # Above top-left corner (preferred)
        (bx1, by1),  # Inside top-left corner
        (bx1, by2 - label_h),  # Inside bottom-left corner
        (bx1, by2),  # Below bottom-left corner
        (bx2 - label_w, by1 - label_h),  # Above top-right corner
        (bx2 - label_w, by1),  # Inside top-right corner
    ]

    clamped_candidates: List[Tuple[int, int, int, int]] = []
    for cx, cy in candidates:
        lx1 = min(max(cx, 0), max(0, img_w - label_w))
        ly1 = min(max(cy, min_y), max(min_y, img_h - label_h))
        lx2 = min(lx1 + label_w, img_w)
        ly2 = min(ly1 + label_h, img_h)
        rect = (lx1, ly1, lx2, ly2)
        if all(not _rects_overlap(rect, occ) for occ in occupied):
            return rect
        clamped_candidates.append(rect)

    # Try small vertical offsets if all canonical spots overlap.
    base_x, base_y, _, _ = clamped_candidates[0]
    for step in range(1, 5):
        ly1 = min(max(base_y - step * (label_h + 2), min_y), max(min_y, img_h - label_h))
        rect = (base_x, ly1, min(base_x + label_w, img_w), min(ly1 + label_h, img_h))
        if all(not _rects_overlap(rect, occ) for occ in occupied):
            return rect

    return clamped_candidates[0]


def annotate_chair_detections(
    image_bgr: np.ndarray,
    detections: Sequence[ChairDetectionSchema],
    *,
    title_prefix: Optional[str] = None,
    subtitle: Optional[str] = None,
    show_banner: bool = True,
) -> np.ndarray:
    """Return a newly allocated annotated copy of ``image_bgr``.

    Never modifies the input array in place.
    """
    if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim != 3:
        raise ValueError("annotate_chair_detections expects a non-empty 3-channel BGR image.")

    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    box_t, font_scale, font_t, pad = _compute_style(w, h)
    font = cv2.FONT_HERSHEY_SIMPLEX

    total_chairs = len(detections)
    occupied: List[Tuple[int, int, int, int]] = []
    min_label_y = 0

    # Place count banner INSIDE a small top bar appended above the image so we
    # never cover chairs near the top edge of the photograph!
    banner_h = 0
    if show_banner:
        banner_font_scale = max(0.55, min(1.5, w / 920.0))
        banner_t = max(1, int(round(banner_font_scale * 2.0)))
        headline = f"TOTAL CHAIRS DETECTED: {total_chairs}"
        if title_prefix:
            headline = f"{title_prefix}  |  {headline}"
        (_, th), base = cv2.getTextSize(headline, font, banner_font_scale, banner_t)
        banner_h = th + base + int(round(banner_font_scale * 28))
        if subtitle:
            sub_scale = max(0.40, banner_font_scale * 0.65)
            (_, sth), sbase = cv2.getTextSize(subtitle, font, sub_scale, 1)
            banner_h += sth + sbase + 8

        banner = np.full((banner_h, w, 3), _BANNER_BG_COLOR, dtype=np.uint8)
        cv2.rectangle(banner, (0, banner_h - 3), (w, banner_h), _BANNER_ACCENT_COLOR, -1)
        cv2.putText(
            banner,
            headline,
            (max(12, int(w * 0.018)), th + int(round(banner_font_scale * 12))),
            font,
            banner_font_scale,
            _TEXT_COLOR,
            banner_t,
            cv2.LINE_AA,
        )
        if subtitle:
            sub_scale = max(0.40, banner_font_scale * 0.65)
            cv2.putText(
                banner,
                subtitle,
                (max(12, int(w * 0.018)), banner_h - 10),
                font,
                sub_scale,
                (195, 220, 205),
                1,
                cv2.LINE_AA,
            )

    # Draw bounding boxes first, then labels on top for crisp legibility.
    for det in detections:
        x1 = int(round(min(max(det.x1, 0.0), w - 1)))
        y1 = int(round(min(max(det.y1, 0.0), h - 1)))
        x2 = int(round(min(max(det.x2, 0.0), w - 1)))
        y2 = int(round(min(max(det.y2, 0.0), h - 1)))
        if x2 <= x1 or y2 <= y1:
            continue
        cv2.rectangle(canvas, (x1, y1), (x2, y2), _BOX_COLOR, box_t, cv2.LINE_AA)

    for det in detections:
        x1 = int(round(min(max(det.x1, 0.0), w - 1)))
        y1 = int(round(min(max(det.y1, 0.0), h - 1)))
        x2 = int(round(min(max(det.x2, 0.0), w - 1)))
        y2 = int(round(min(max(det.y2, 0.0), h - 1)))
        if x2 <= x1 or y2 <= y1:
            continue

        pct = int(round(det.confidence * 100.0))
        label = f"Chair {det.chair_number:02d} | {pct}%"
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_t)
        lw = tw + 2 * pad
        lh = th + baseline + 2 * pad

        # If image is smaller than label box, shrink font scale dynamically.
        local_scale = font_scale
        local_t = font_t
        if lw > w:
            local_scale = max(0.30, font_scale * (w / float(lw)) * 0.95)
            local_t = 1
            (tw, th), baseline = cv2.getTextSize(label, font, local_scale, local_t)
            lw = min(w, tw + 2 * pad)
            lh = min(h, th + baseline + 2 * pad)

        lx1, ly1, lx2, ly2 = _place_label_rect(
            x1, y1, x2, y2, lw, lh, w, h, occupied, min_y=min_label_y
        )
        occupied.append((lx1, ly1, lx2, ly2))

        cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), _LABEL_BG_COLOR, -1)
        cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), _BOX_COLOR, 1)
        text_y = min(ly2 - pad, ly1 + pad + th)
        cv2.putText(
            canvas,
            label,
            (lx1 + pad, text_y),
            font,
            local_scale,
            _TEXT_COLOR,
            local_t,
            cv2.LINE_AA,
        )

    if show_banner and banner_h > 0:
        return np.vstack((banner, canvas))
    return canvas


def build_side_by_side_comparison(
    original_annotated: np.ndarray,
    enhanced_annotated: np.ndarray,
    *,
    summary_text: Optional[str] = None,
    max_panel_width: int = 960,
) -> np.ndarray:
    """Create a balanced side-by-side comparison image with matching heights."""
    h1, w1 = original_annotated.shape[:2]
    h2, w2 = enhanced_annotated.shape[:2]

    target_w = min(max(w1, w2), max_panel_width)
    scale1 = target_w / float(max(1, w1))
    scale2 = target_w / float(max(1, w2))
    nh1 = max(1, int(round(h1 * scale1)))
    nh2 = max(1, int(round(h2 * scale2)))

    left = cv2.resize(
        original_annotated,
        (target_w, nh1),
        interpolation=cv2.INTER_AREA if scale1 < 1.0 else cv2.INTER_LINEAR,
    )
    right = cv2.resize(
        enhanced_annotated,
        (target_w, nh2),
        interpolation=cv2.INTER_AREA if scale2 < 1.0 else cv2.INTER_LINEAR,
    )

    target_h = max(nh1, nh2)
    divider_w = 8

    def _pad_to_height(img: np.ndarray, th: int) -> np.ndarray:
        if img.shape[0] == th:
            return img
        padded = np.full((th, img.shape[1], 3), 24, dtype=np.uint8)
        padded[: img.shape[0], :] = img
        return padded

    left_p = _pad_to_height(left, target_h)
    right_p = _pad_to_height(right, target_h)
    divider = np.full((target_h, divider_w, 3), 46, dtype=np.uint8)
    combined = np.hstack((left_p, divider, right_p))

    if summary_text:
        bar_h = 44
        bar = np.full((bar_h, combined.shape[1], 3), 20, dtype=np.uint8)
        font_scale = max(0.45, min(0.85, combined.shape[1] / 2100.0))
        cv2.putText(
            bar,
            summary_text,
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )
        combined = np.vstack((combined, bar))

    return combined


# ==============================================================================
# Phase 4 Diagnostic Visualizations (separate from user-facing annotations)
# ==============================================================================


def draw_tile_grid_diagnostic(
    image_bgr: np.ndarray,
    tiles: Sequence[object],
    kept_detections: Sequence[ChairDetectionSchema] = (),
) -> np.ndarray:
    """Overlay tile boundaries, tile indices, and final kept detections."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(1, int(round(max(w, h) / 700.0)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(1.0, max(w, h) / 1800.0))

    tile_palette = [(255, 190, 40), (80, 210, 255), (255, 140, 220), (120, 240, 180)]
    for i, t in enumerate(tiles):
        color = tile_palette[i % len(tile_palette)]
        x1, y1, x2, y2 = int(t.x1), int(t.y1), int(t.x2), int(t.y2)  # type: ignore[attr-defined]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"T{getattr(t, 'index', i)}",
            (min(w - 30, x1 + 6), min(h - 8, y1 + 22)),
            font,
            font_scale,
            color,
            2,
            cv2.LINE_AA,
        )

    for det in kept_detections:
        cv2.rectangle(
            canvas,
            (int(det.x1), int(det.y1)),
            (int(det.x2), int(det.y2)),
            _BOX_COLOR,
            max(1, thickness),
            cv2.LINE_AA,
        )
    return canvas


def draw_fusion_diagnostic(
    image_bgr: np.ndarray,
    kept_detections: Sequence[ChairDetectionSchema],
    suppressed_boxes: Sequence[object],
) -> np.ndarray:
    """Visualize final kept boxes (green) vs. suppressed duplicates (red/orange)."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(max(w, h) / 550.0)))

    for sup in suppressed_boxes:
        raw = getattr(sup, "raw", sup)
        cv2.rectangle(
            canvas,
            (int(raw.x1), int(raw.y1)),
            (int(raw.x2), int(raw.y2)),
            (40, 80, 245),  # Red-orange for suppressed duplicates
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    for det in kept_detections:
        cv2.rectangle(
            canvas,
            (int(det.x1), int(det.y1)),
            (int(det.x2), int(det.y2)),
            _BOX_COLOR,
            thickness,
            cv2.LINE_AA,
        )

    legend = f"KEPT: {len(kept_detections)} (green) | SUPPRESSED DUPLICATES: {len(suppressed_boxes)} (red)"
    bar = np.full((38, w, 3), 24, dtype=np.uint8)
    cv2.putText(bar, legend, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 245, 245), 1, cv2.LINE_AA)
    return np.vstack((bar, canvas))


def draw_ground_truth_overlay(
    image_bgr: np.ndarray,
    gt_boxes: Sequence[Tuple[float, float, float, float]],
    tp_boxes: Sequence[Tuple[float, float, float, float]] = (),
    fp_boxes: Sequence[Tuple[float, float, float, float]] = (),
    fn_boxes: Sequence[Tuple[float, float, float, float]] = (),
) -> np.ndarray:
    """Overlay verified ground-truth boxes (cyan) and TP/FP/FN diagnostic boxes."""
    canvas = image_bgr.copy()
    w = canvas.shape[1]
    for x1, y1, x2, y2 in gt_boxes:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (255, 220, 0), 2)
    for x1, y1, x2, y2 in tp_boxes:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (46, 204, 113), 2)
    for x1, y1, x2, y2 in fp_boxes:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (50, 60, 240), 2)
    for x1, y1, x2, y2 in fn_boxes:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 165, 255), 2)
    legend = f"GT:{len(gt_boxes)} (cyan) | TP:{len(tp_boxes)} (green) | FP:{len(fp_boxes)} (red) | FN:{len(fn_boxes)} (orange)"
    bar = np.full((36, w, 3), 24, dtype=np.uint8)
    cv2.putText(bar, legend, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 245, 245), 1, cv2.LINE_AA)
    return np.vstack((bar, canvas))
