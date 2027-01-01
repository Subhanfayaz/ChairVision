"""Overlapping tiled inference and Global+Tiled detection fusion for ChairVision.

Design highlights:
- Operates on original-resolution BGR images (avoids destroying small-chair
  detail by downscaling to 1280 before slicing tiles).
- Covers 100% of portrait, landscape, and small images including flush edge tiles.
- Processes tiles sequentially by default to keep peak RAM low (16 GB MacBook
  and future Railway CPU containers).
- Enforces configurable safety limits (max_image_dimension, max_tiles,
  max_accepted_detections) and emits explicit warnings rather than silently
  truncating results.
- Fusion strategy combines IoU suppression with boundary-containment checks so
  partial tile-edge fragments are removed while distinct overlapping chairs are
  preserved.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.core.config import (
    DetectionDefaults,
    DetectionStrategy,
    DevicePreference,
    TilingDefaults,
)
from app.core.exceptions import DetectionError
from app.schemas.detection import (
    DetectionConfig,
    DetectionOutput,
    DetectionResultSchema,
)
from app.schemas.preprocessing import ImageDimensionsSchema
from app.services.detection_service import DetectionService
from app.utils.bounding_boxes import (
    bbox_area,
    clip_bbox,
    compute_area_ratio,
    compute_aspect_similarity,
    compute_iou,
    compute_ios,
    compute_normalized_center_distance,
)
from app.utils.chair_counter import RawChairDetection, count_and_number_chairs
from app.utils.visualization import annotate_chair_detections


@dataclass(frozen=True)
class TileSpec:
    """Pixel coordinates of a single overlapping tile in original-image space."""

    index: int
    row: int
    col: int
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


@dataclass(frozen=True)
class TaggedDetection:
    """Candidate detection tagged with origin metadata for fusion diagnostics."""

    raw: RawChairDetection
    source: str  # "global" or "tile"
    tile_index: Optional[int] = None
    touches_internal_edge: bool = False
    tile_bounds: Optional[Tuple[int, int, int, int]] = None
    min_internal_edge_dist_px: Optional[float] = None
    suppression_reason: Optional[str] = None


@dataclass(frozen=True)
class FusionResult:
    """Output of duplicate suppression and Global+Tiled detection fusion."""

    kept: List[RawChairDetection]
    suppressed: List[TaggedDetection]
    pre_fusion_count: int
    suppressed_count: int
    fusion_time_ms: float
    suppression_reasons: Dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class TiledDetectionDiagnostics:
    """Detailed diagnostic breakdown for tiled/fused inference runs."""

    tiles: List[TileSpec] = field(default_factory=list)
    tile_extraction_time_ms: float = 0.0
    global_inference_time_ms: float = 0.0
    tile_inference_time_ms: float = 0.0
    fusion_time_ms: float = 0.0
    raw_global_count: int = 0
    raw_tile_count: int = 0
    pre_fusion_boxes: List[TaggedDetection] = field(default_factory=list)
    suppressed_boxes: List[TaggedDetection] = field(default_factory=list)


@dataclass(frozen=True)
class TiledDetectionResult:
    """Complete result returned by TiledDetectionService."""

    output: DetectionOutput
    diagnostics: TiledDetectionDiagnostics


def _axis_starts(length: int, tile_size: int, overlap: float) -> List[int]:
    """Generate evenly distributed tile start indices covering [0, length].

    Avoids redundant near-duplicate trailing tiles when ``(length - tile_size)``
    slightly exceeds a multiple of ``step``.
    """
    if length <= tile_size:
        return [0]
    step = max(1, int(round(tile_size * (1.0 - overlap))))
    last_start = length - tile_size
    n_intervals = math.ceil(last_start / float(step))
    if n_intervals == 1:
        return [0, last_start]
    starts = [int(round(i * last_start / float(n_intervals))) for i in range(n_intervals + 1)]
    # Guarantee exact boundary coverage and strictly increasing positions.
    starts[0] = 0
    starts[-1] = last_start
    return sorted(set(starts))


def generate_tiles(
    width: int,
    height: int,
    *,
    tile_size: int = TilingDefaults.tile_size,
    overlap_x: float = TilingDefaults.overlap_x,
    overlap_y: float = TilingDefaults.overlap_y,
    max_tiles: int = TilingDefaults.max_tiles,
) -> Tuple[List[TileSpec], bool]:
    """Compute overlapping tile coordinates covering 100% of ``(width, height)``.

    Returns:
        ``(tiles, limit_reached)``
    """
    if width <= 0 or height <= 0:
        raise DetectionError(f"Invalid image dimensions for tiling: {width}x{height}.")
    if tile_size < 64:
        raise DetectionError(f"tile_size must be >= 64, got {tile_size}.")
    if not (0.0 <= overlap_x < 0.75) or not (0.0 <= overlap_y < 0.75):
        raise DetectionError("Tile overlap ratios must be in [0.0, 0.75).")
    if max_tiles < 1:
        raise DetectionError(f"max_tiles must be >= 1, got {max_tiles}.")

    tw = min(tile_size, width)
    th = min(tile_size, height)
    xs = _axis_starts(width, tw, overlap_x)
    ys = _axis_starts(height, th, overlap_y)

    tiles: List[TileSpec] = []
    limit_reached = False
    idx = 0
    for r, y1 in enumerate(ys):
        for c, x1 in enumerate(xs):
            if idx >= max_tiles:
                limit_reached = True
                return tiles, limit_reached
            x2 = min(width, x1 + tw)
            y2 = min(height, y1 + th)
            tiles.append(TileSpec(index=idx, row=r, col=c, x1=x1, y1=y1, x2=x2, y2=y2))
            idx += 1
    return tiles, limit_reached


def _touches_internal_tile_edge(
    local_box: Tuple[float, float, float, float],
    tile: TileSpec,
    img_w: int,
    img_h: int,
    margin_px: float = 4.0,
) -> bool:
    """Return True if a tile-local box touches an edge that is NOT an outer image border."""
    lx1, ly1, lx2, ly2 = local_box
    if tile.x1 > 0 and lx1 <= margin_px:
        return True
    if tile.y1 > 0 and ly1 <= margin_px:
        return True
    if tile.x2 < img_w and lx2 >= tile.width - margin_px:
        return True
    if tile.y2 < img_h and ly2 >= tile.height - margin_px:
        return True
    return False


def _min_internal_edge_distance(
    local_box: Tuple[float, float, float, float],
    tile: TileSpec,
    img_w: int,
    img_h: int,
) -> Optional[float]:
    """Return minimum pixel distance to any INTERNAL tile edge (None if outer-only)."""
    lx1, ly1, lx2, ly2 = local_box
    dists: List[float] = []
    if tile.x1 > 0:
        dists.append(max(0.0, lx1))
    if tile.y1 > 0:
        dists.append(max(0.0, ly1))
    if tile.x2 < img_w:
        dists.append(max(0.0, tile.width - lx2))
    if tile.y2 < img_h:
        dists.append(max(0.0, tile.height - ly2))
    return round(min(dists), 2) if dists else None


def _containment_ratio(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    """Compute inter / min(area(A), area(B)) to detect truncated fragments."""
    return compute_ios(box_a, box_b)


def fuse_and_suppress_duplicates(
    candidates: Sequence[TaggedDetection],
    *,
    dup_iou_threshold: float = TilingDefaults.fusion_dup_iou_threshold,
    boundary_containment_threshold: float = TilingDefaults.boundary_containment_threshold,
    offset_dup_iou_threshold: float = TilingDefaults.offset_dup_iou_threshold,
    offset_dup_area_ratio_min: float = TilingDefaults.offset_dup_area_ratio_min,
    offset_dup_aspect_sim_min: float = TilingDefaults.offset_dup_aspect_sim_min,
    offset_dup_center_dist_max: float = TilingDefaults.offset_dup_center_dist_max,
    enable_unmatched_tile_guard: bool = False,
    global_pass_ran: bool = False,
    global_corroboration_iou: float = TilingDefaults.global_corroboration_iou,
    unmatched_tile_min_confidence: float = TilingDefaults.unmatched_tile_min_confidence,
    unmatched_edge_min_confidence: float = TilingDefaults.unmatched_edge_min_confidence,
) -> FusionResult:
    """Merge global and/or tile detections while preserving distinct nearby chairs.

    Phase 7B refined conservative strategy (no transitive merging):
    1. When ``enable_unmatched_tile_guard=True`` and global detections are present,
       reject uncorroborated very-low-confidence tile detections (common source
       of writing-tablet / crop-fragment / empty-corridor false positives) while
       retaining valid unmatched small chairs with sufficient confidence.
    2. Sort remaining candidates deterministically:
       - Interior (non-internal-edge) boxes before truncated edge-touching boxes.
       - Higher confidence first.
       - Larger area, then deterministic coordinate tie-break (x1, y1, x2, y2).
    3. Suppress candidate ``c`` against an already-kept box ``k`` if any holds:
       a) ``IoU(c, k) >= dup_iou_threshold`` (probable duplicate).
       b) ``c`` is smaller (``area(c) < 0.90 * area(k)``) AND ``IoS(c, k) >=
          boundary_containment_threshold`` AND (``c`` touches an internal tile
          edge OR ``c.confidence < k.confidence``) — removes nested fragments.
       c) Cross-source or cross-tile offset duplicate: distinct origin
          (different source or tile index), ``IoU >= offset_dup_iou_threshold``,
          similar area ratio and aspect ratio, and close normalized centers.
    """
    t0 = time.perf_counter()
    if not candidates:
        return FusionResult(
            kept=[],
            suppressed=[],
            pre_fusion_count=0,
            suppressed_count=0,
            fusion_time_ms=0.0,
            suppression_reasons={},
        )

    suppressed: List[TaggedDetection] = []
    reasons: Dict[str, int] = {}

    def _record_suppressed(item: TaggedDetection, reason: str) -> None:
        reasons[reason] = reasons.get(reason, 0) + 1
        suppressed.append(
            TaggedDetection(
                raw=item.raw,
                source=item.source,
                tile_index=item.tile_index,
                touches_internal_edge=item.touches_internal_edge,
                tile_bounds=item.tile_bounds,
                min_internal_edge_dist_px=item.min_internal_edge_dist_px,
                suppression_reason=reason,
            )
        )

    # Step 1: Optional unmatched low-confidence tile FP guard (FUSED mode only).
    # Note: MUST check global_pass_ran so a global pass returning 0 chairs (e.g. empty
    # corridor) does NOT silently disable the guard!
    has_global = global_pass_ran or any(c.source == "global" for c in candidates)
    global_boxes = [
        (c.raw.x1, c.raw.y1, c.raw.x2, c.raw.y2) for c in candidates if c.source == "global"
    ]
    active: List[TaggedDetection] = []
    if enable_unmatched_tile_guard and has_global:
        for item in candidates:
            if item.source == "tile":
                cbox = (item.raw.x1, item.raw.y1, item.raw.x2, item.raw.y2)
                corroborated = any(
                    compute_iou(cbox, gbox) >= global_corroboration_iou
                    for gbox in global_boxes
                )
                if not corroborated:
                    min_req = (
                        unmatched_edge_min_confidence
                        if item.touches_internal_edge
                        else unmatched_tile_min_confidence
                    )
                    if item.raw.confidence < min_req:
                        reason = (
                            "unmatched_edge_low_conf"
                            if item.touches_internal_edge
                            else "unmatched_tile_low_conf"
                        )
                        _record_suppressed(item, reason)
                        continue
            active.append(item)
    else:
        active = list(candidates)

    # Step 2: Deterministic interior-first, confidence-ordered ranking.
    ordered = sorted(
        active,
        key=lambda item: (
            0 if not item.touches_internal_edge else 1,
            -float(item.raw.confidence),
            -bbox_area((item.raw.x1, item.raw.y1, item.raw.x2, item.raw.y2)),
            float(item.raw.x1),
            float(item.raw.y1),
            float(item.raw.x2),
            float(item.raw.y2),
        ),
    )

    kept_tagged: List[TaggedDetection] = []

    # Step 3: Non-transitive duplicate suppression against already-kept boxes only.
    for cand in ordered:
        cbox = (cand.raw.x1, cand.raw.y1, cand.raw.x2, cand.raw.y2)
        carea = bbox_area(cbox)
        dup_reason: Optional[str] = None

        for k in kept_tagged:
            kbox = (k.raw.x1, k.raw.y1, k.raw.x2, k.raw.y2)
            iou = compute_iou(cbox, kbox)
            if iou >= dup_iou_threshold:
                dup_reason = "iou_dup"
                break

            karea = bbox_area(kbox)
            if carea < karea * 0.90:
                contain = compute_ios(cbox, kbox)
                if contain >= boundary_containment_threshold and (
                    cand.touches_internal_edge or cand.raw.confidence < k.raw.confidence
                ):
                    dup_reason = (
                        "boundary_fragment"
                        if cand.touches_internal_edge
                        else "containment_dup"
                    )
                    break

            # Cross-source / cross-tile offset duplicate (same scale, similar aspect, close centers).
            same_origin = cand.source == k.source and cand.tile_index == k.tile_index
            if (
                not same_origin
                and iou >= offset_dup_iou_threshold
                and compute_area_ratio(cbox, kbox) >= offset_dup_area_ratio_min
                and compute_aspect_similarity(cbox, kbox) >= offset_dup_aspect_sim_min
                and compute_normalized_center_distance(cbox, kbox)
                <= offset_dup_center_dist_max
            ):
                dup_reason = "cross_source_offset_dup"
                break

        if dup_reason is not None:
            _record_suppressed(cand, dup_reason)
        else:
            kept_tagged.append(cand)

    fusion_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    return FusionResult(
        kept=[k.raw for k in kept_tagged],
        suppressed=suppressed,
        pre_fusion_count=len(candidates),
        suppressed_count=len(suppressed),
        fusion_time_ms=fusion_ms,
        suppression_reasons=reasons,
    )


class TiledDetectionService:
    """Runs overlapping tiled inference and optional Global+Tiled fusion."""

    def __init__(
        self,
        detection_service: DetectionService,
        defaults: Optional[TilingDefaults] = None,
    ) -> None:
        self.detection_service = detection_service
        self.defaults = defaults or TilingDefaults()

    def detect(
        self,
        image_bgr: np.ndarray,
        config: Optional[DetectionConfig] = None,
        *,
        strategy: DetectionStrategy = DetectionStrategy.FUSED,
        tile_size: Optional[int] = None,
        overlap_x: Optional[float] = None,
        overlap_y: Optional[float] = None,
        dup_iou_threshold: Optional[float] = None,
        boundary_containment_threshold: Optional[float] = None,
        max_tiles: Optional[int] = None,
        max_accepted_detections: Optional[int] = None,
        title_prefix: Optional[str] = None,
        annotate: bool = True,
    ) -> TiledDetectionResult:
        """Run tiled or fused detection preserving full original-image coordinates."""
        if (
            image_bgr is None
            or not isinstance(image_bgr, np.ndarray)
            or image_bgr.size == 0
            or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3
        ):
            raise DetectionError(
                "TiledDetectionService requires a non-empty 3-channel BGR uint8 image."
            )

        t_total0 = time.perf_counter()
        cfg = config or DetectionConfig()
        ts = int(tile_size if tile_size is not None else self.defaults.tile_size)
        ox = float(overlap_x if overlap_x is not None else self.defaults.overlap_x)
        oy = float(overlap_y if overlap_y is not None else self.defaults.overlap_y)
        dup_iou = float(
            dup_iou_threshold
            if dup_iou_threshold is not None
            else self.defaults.fusion_dup_iou_threshold
        )
        bct = float(
            boundary_containment_threshold
            if boundary_containment_threshold is not None
            else self.defaults.boundary_containment_threshold
        )
        mt = int(max_tiles if max_tiles is not None else self.defaults.max_tiles)
        max_acc = int(
            max_accepted_detections
            if max_accepted_detections is not None
            else self.defaults.max_accepted_detections
        )

        h, w = image_bgr.shape[:2]
        warnings: List[str] = []

        if max(w, h) > self.defaults.max_image_dimension:
            raise DetectionError(
                f"Image dimension ({w}x{h}) exceeds safety limit "
                f"max_image_dimension={self.defaults.max_image_dimension}."
            )

        # Pure global shortcut if requested
        if strategy == DetectionStrategy.GLOBAL:
            out = self.detection_service.detect_image(
                image_bgr, config=cfg, title_prefix=title_prefix, annotate=annotate
            )
            meta = out.metadata.model_copy(
                update={
                    "selected_strategy": DetectionStrategy.GLOBAL,
                    "tiled_used": False,
                    "tiles_processed": 0,
                    "total_processing_time_ms": round(
                        (time.perf_counter() - t_total0) * 1000.0, 4
                    ),
                    "pre_fusion_count": out.metadata.total_chairs,
                    "suppressed_duplicates_count": 0,
                }
            )
            return TiledDetectionResult(
                output=DetectionOutput(
                    image_bgr=out.image_bgr,
                    annotated_image=out.annotated_image,
                    metadata=meta,
                    annotation_time_ms=out.annotation_time_ms,
                ),
                diagnostics=TiledDetectionDiagnostics(
                    global_inference_time_ms=out.metadata.inference_time_ms,
                    raw_global_count=out.metadata.total_chairs,
                ),
            )

        # Generate overlapping tiles covering 100% of the image.
        t_ext0 = time.perf_counter()
        tiles, tile_limit_hit = generate_tiles(
            w, h, tile_size=ts, overlap_x=ox, overlap_y=oy, max_tiles=mt
        )
        tile_extract_ms = round((time.perf_counter() - t_ext0) * 1000.0, 4)

        if tile_limit_hit:
            warnings.append(
                f"Maximum tile limit ({mt}) reached for {w}x{h} image with "
                f"tile_size={ts}; results may be incomplete."
            )

        tagged_candidates: List[TaggedDetection] = []
        raw_global_count = 0
        raw_tile_count = 0
        global_inf_ms = 0.0
        tile_inf_ms = 0.0
        actual_device = "cpu"

        # A. Optional global full-image pass (provides large-object context in FUSED mode).
        if strategy == DetectionStrategy.FUSED:
            g_out = self.detection_service.detect_image(
                image_bgr, config=cfg, annotate=False
            )
            global_inf_ms = g_out.metadata.inference_time_ms
            actual_device = g_out.metadata.inference_device
            raw_global_count = len(g_out.metadata.detections)
            warnings.extend(g_out.metadata.warnings)
            for d in g_out.metadata.detections:
                tagged_candidates.append(
                    TaggedDetection(
                        raw=RawChairDetection(
                            class_id=d.class_id,
                            class_name=d.class_name,
                            confidence=d.confidence,
                            x1=d.x1,
                            y1=d.y1,
                            x2=d.x2,
                            y2=d.y2,
                        ),
                        source="global",
                        tile_index=None,
                        touches_internal_edge=False,
                    )
                )

        # B. Sequential tile inference (preserves native pixel resolution & low RAM).
        for tile in tiles:
            crop = np.ascontiguousarray(image_bgr[tile.y1 : tile.y2, tile.x1 : tile.x2])
            t_out = self.detection_service.detect_image(
                crop, config=cfg, annotate=False
            )
            tile_inf_ms += t_out.metadata.inference_time_ms
            actual_device = t_out.metadata.inference_device
            for w_msg in t_out.metadata.warnings:
                if w_msg not in warnings:
                    warnings.append(w_msg)

            for d in t_out.metadata.detections:
                local_box = (d.x1, d.y1, d.x2, d.y2)
                touches = _touches_internal_tile_edge(local_box, tile, w, h)
                edge_dist = _min_internal_edge_distance(local_box, tile, w, h)
                # Transform tile-local xyxy into original image space ONCE.
                global_raw = (
                    d.x1 + tile.x1,
                    d.y1 + tile.y1,
                    d.x2 + tile.x1,
                    d.y2 + tile.y1,
                )
                clipped = clip_bbox(global_raw, w, h, min_side_px=DetectionDefaults.min_box_side_px)
                if clipped is None:
                    continue
                raw_tile_count += 1
                tagged_candidates.append(
                    TaggedDetection(
                        raw=RawChairDetection(
                            class_id=d.class_id,
                            class_name=d.class_name,
                            confidence=d.confidence,
                            x1=clipped[0],
                            y1=clipped[1],
                            x2=clipped[2],
                            y2=clipped[3],
                        ),
                        source="tile",
                        tile_index=tile.index,
                        touches_internal_edge=touches,
                        tile_bounds=(tile.x1, tile.y1, tile.x2, tile.y2),
                        min_internal_edge_dist_px=edge_dist,
                    )
                )

        tile_inf_ms = round(tile_inf_ms, 4)

        # C. Duplicate suppression & fusion.
        fusion = fuse_and_suppress_duplicates(
            tagged_candidates,
            dup_iou_threshold=dup_iou,
            boundary_containment_threshold=bct,
            offset_dup_iou_threshold=self.defaults.offset_dup_iou_threshold,
            offset_dup_area_ratio_min=self.defaults.offset_dup_area_ratio_min,
            offset_dup_aspect_sim_min=self.defaults.offset_dup_aspect_sim_min,
            offset_dup_center_dist_max=self.defaults.offset_dup_center_dist_max,
            enable_unmatched_tile_guard=(
                self.defaults.enable_unmatched_tile_guard
                and strategy == DetectionStrategy.FUSED
            ),
            global_pass_ran=(strategy == DetectionStrategy.FUSED),
            global_corroboration_iou=self.defaults.global_corroboration_iou,
            unmatched_tile_min_confidence=self.defaults.unmatched_tile_min_confidence,
            unmatched_edge_min_confidence=self.defaults.unmatched_edge_min_confidence,
        )

        kept_raw = fusion.kept
        max_det_reached = False
        if len(kept_raw) > max_acc:
            max_det_reached = True
            warnings.append(
                f"Maximum accepted detection limit ({max_acc}) reached after fusion; "
                f"truncating from {len(kept_raw)} to {max_acc} highest-confidence chairs."
            )
            kept_raw = sorted(kept_raw, key=lambda r: r.confidence, reverse=True)[:max_acc]

        summary = count_and_number_chairs(kept_raw, image_width=w, image_height=h)

        # D. Annotation.
        t_ann0 = time.perf_counter()
        if annotate:
            mean_str = (
                f"{summary.mean_confidence * 100:.1f}%"
                if summary.mean_confidence is not None
                else "n/a"
            )
            subtitle = (
                f"{strategy.value.upper()} ({len(tiles)} tiles, ts={ts}) | "
                f"Mean conf: {mean_str} | Device: {actual_device.upper()} | "
                f"imgsz={cfg.imgsz} | conf>={cfg.confidence_threshold:.2f} | "
                f"inf={global_inf_ms + tile_inf_ms:.1f} ms"
            )
            annotated = annotate_chair_detections(
                image_bgr,
                summary.detections,
                title_prefix=title_prefix or strategy.value.upper(),
                subtitle=subtitle,
                show_banner=True,
            )
        else:
            annotated = image_bgr.copy()
        ann_ms = round((time.perf_counter() - t_ann0) * 1000.0, 4)
        total_ms = round((time.perf_counter() - t_total0) * 1000.0, 4)

        meta = DetectionResultSchema(
            total_chairs=summary.total_chairs,
            min_confidence=summary.min_confidence,
            max_confidence=summary.max_confidence,
            mean_confidence=summary.mean_confidence,
            detections=summary.detections,
            inference_device=actual_device,
            requested_device=cfg.device,
            detection_config=cfg,
            image_dimensions=ImageDimensionsSchema(width=w, height=h),
            inference_time_ms=round(global_inf_ms + tile_inf_ms, 4),
            rejected_invalid_detections=0,
            max_det_reached=max_det_reached,
            warnings=warnings,
            selected_strategy=strategy,
            tiled_used=len(tiles) > 0,
            tiles_processed=len(tiles),
            total_processing_time_ms=total_ms,
            pre_fusion_count=fusion.pre_fusion_count,
            suppressed_duplicates_count=fusion.suppressed_count,
        )

        return TiledDetectionResult(
            output=DetectionOutput(
                image_bgr=image_bgr.copy(),
                annotated_image=annotated,
                metadata=meta,
                annotation_time_ms=ann_ms,
            ),
            diagnostics=TiledDetectionDiagnostics(
                tiles=tiles,
                tile_extraction_time_ms=tile_extract_ms,
                global_inference_time_ms=round(global_inf_ms, 4),
                tile_inference_time_ms=tile_inf_ms,
                fusion_time_ms=fusion.fusion_time_ms,
                raw_global_count=raw_global_count,
                raw_tile_count=raw_tile_count,
                pre_fusion_boxes=list(tagged_candidates),
                suppressed_boxes=fusion.suppressed,
            ),
        )
