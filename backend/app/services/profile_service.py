"""Intelligent configurable detection profiles for ChairVision (Phase 4).

Profiles:
- FAST:          Global YOLO11n at imgsz=640 (simple scenes / lowest latency).
- BALANCED:      Global YOLO11n at imgsz=960 (general classrooms).
- HIGH_ACCURACY: High-res global (1280) or fused global+tiled inference on
                 large images (dense classrooms).
- AUTO:          Analyzes image dimensions, lighting quality, and an initial
                 fast probe with **bounded escalation** (at most 1 escalation).
                 Does NOT assume zero detections implies missed chairs.

NOTE: Profile defaults remain configurable and provisional until verified
ground-truth evaluation covers a larger positive classroom set.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from app.core.config import (
    AutoProfileThresholds,
    DetectionProfile,
    DetectionStrategy,
    DevicePreference,
    ProcessingMode,
    TilingDefaults,
)
from app.schemas.detection import DetectionConfig, DetectionOutput
from app.services.detection_service import DetectionService
from app.services.tiling_service import TiledDetectionDiagnostics, TiledDetectionService
from app.utils.bounding_boxes import compute_iou
from app.utils.image_quality import analyze_image_quality
from app.utils.visualization import annotate_chair_detections


@dataclass(frozen=True)
class ProfileExecutionResult:
    """Result returned by ProfileDetectionService with decision provenance."""

    output: DetectionOutput
    requested_profile: DetectionProfile
    selected_strategy: DetectionStrategy
    actual_imgsz: int
    tiled_used: bool
    tiles_processed: int
    selection_reason: str
    total_processing_time_ms: float
    diagnostics: Optional[TiledDetectionDiagnostics] = None


class ProfileDetectionService:
    """Executes FAST, BALANCED, HIGH_ACCURACY, and AUTO detection profiles."""

    def __init__(
        self,
        detection_service: DetectionService,
        tiling_service: Optional[TiledDetectionService] = None,
        auto_thresholds: Optional[AutoProfileThresholds] = None,
        tiling_defaults: Optional[TilingDefaults] = None,
    ) -> None:
        self.detection_service = detection_service
        self.tiling_defaults = tiling_defaults or TilingDefaults()
        self.tiling_service = tiling_service or TiledDetectionService(
            detection_service=detection_service, defaults=self.tiling_defaults
        )
        self.auto_thresholds = auto_thresholds or AutoProfileThresholds()

    def detect_with_profile(
        self,
        image_bgr: np.ndarray,
        profile: DetectionProfile = DetectionProfile.AUTO,
        *,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_det: int = 300,
        device: DevicePreference = DevicePreference.AUTO,
        processing_mode: ProcessingMode = ProcessingMode.ADAPTIVE,
        tile_size: Optional[int] = None,
        overlap: Optional[float] = None,
        force_fused_high_accuracy: bool = True,
        annotate: bool = True,
    ) -> ProfileExecutionResult:
        """Run chair detection under the requested profile with full provenance."""
        t0 = time.perf_counter()
        if isinstance(profile, str):
            profile = DetectionProfile(profile.lower())

        h, w = image_bgr.shape[:2]
        longest = max(w, h)
        ts = tile_size or self.tiling_defaults.tile_size
        ov = overlap if overlap is not None else self.tiling_defaults.overlap_x

        if profile == DetectionProfile.FAST:
            cfg = DetectionConfig(
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
                imgsz=640,
                max_det=max_det,
                device=device,
                processing_mode=processing_mode,
            )
            reason = "FAST profile: global YOLO11n inference at imgsz=640."
            out = self.detection_service.detect_image(
                image_bgr, config=cfg, title_prefix="FAST", annotate=annotate
            )
            return self._finalize_global(
                out, profile, 640, reason, t0
            )

        if profile == DetectionProfile.BALANCED:
            cfg = DetectionConfig(
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
                imgsz=960,
                max_det=max_det,
                device=device,
                processing_mode=processing_mode,
            )
            reason = "BALANCED profile: global YOLO11n inference at imgsz=960."
            out = self.detection_service.detect_image(
                image_bgr, config=cfg, title_prefix="BALANCED", annotate=annotate
            )
            return self._finalize_global(
                out, profile, 960, reason, t0
            )

        if profile == DetectionProfile.HIGH_ACCURACY:
            use_fused = force_fused_high_accuracy and longest > ts
            cfg = DetectionConfig(
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
                imgsz=1280 if not use_fused else 640,
                max_det=max_det,
                device=device,
                processing_mode=processing_mode,
            )
            if use_fused:
                reason = (
                    f"HIGH_ACCURACY profile: fused global+tiled inference "
                    f"(tile_size={ts}, overlap={ov:.2f}) on {w}x{h} image."
                )
                tiled_res = self.tiling_service.detect(
                    image_bgr,
                    config=cfg,
                    strategy=DetectionStrategy.FUSED,
                    tile_size=ts,
                    overlap_x=ov,
                    overlap_y=ov,
                    title_prefix="HIGH_ACCURACY [FUSED]",
                    annotate=annotate,
                )
                return self._finalize_tiled(
                    tiled_res.output,
                    tiled_res.diagnostics,
                    profile,
                    DetectionStrategy.FUSED,
                    cfg.imgsz,
                    reason,
                    t0,
                )
            reason = (
                f"HIGH_ACCURACY profile: global inference at imgsz=1280 "
                f"(image {w}x{h} fits within single tile_size={ts})."
            )
            out = self.detection_service.detect_image(
                image_bgr, config=cfg, title_prefix="HIGH_ACCURACY", annotate=annotate
            )
            return self._finalize_global(
                out, profile, 1280, reason, t0
            )

        # --- DetectionProfile.AUTO (scene-aware bounded escalation, max 1 escalation) ---
        quality = analyze_image_quality(image_bgr)
        th = self.auto_thresholds
        probe_cfg = DetectionConfig(
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            imgsz=640,
            max_det=max_det,
            device=device,
            processing_mode=processing_mode,
        )
        probe_out = self.detection_service.detect_image(
            image_bgr, config=probe_cfg, title_prefix="AUTO [GLOBAL-640]", annotate=False
        )
        probe_dets = probe_out.metadata.detections
        probe_count = len(probe_dets)

        # Compute scene signals from the fast probe without extra inference.
        img_area = float(max(w * h, 1))
        low_conf_ratio = (
            sum(1 for d in probe_dets if d.confidence < th.low_conf_threshold) / float(probe_count)
            if probe_count > 0
            else 0.0
        )
        small_box_ratio = (
            sum(1 for d in probe_dets if (d.width * d.height) / img_area < th.small_box_area_ratio)
            / float(probe_count)
            if probe_count > 0
            else 0.0
        )
        overlap_pairs = 0
        for i in range(probe_count):
            bi = (probe_dets[i].x1, probe_dets[i].y1, probe_dets[i].x2, probe_dets[i].y2)
            for j in range(i + 1, probe_count):
                bj = (probe_dets[j].x1, probe_dets[j].y1, probe_dets[j].x2, probe_dets[j].y2)
                if compute_iou(bi, bj) >= th.overlap_iou_indicator:
                    overlap_pairs += 1

        # Never escalate merely because probe_count == 0 (image may genuinely be empty).
        if probe_count > 0:
            # 1) High-res dense OR moderately dense with many small/distant chairs -> FUSED
            if longest >= th.high_res_min_longest_side and (
                probe_count >= th.dense_count_escalate_fused
                or (
                    probe_count >= th.moderate_small_count_escalate_fused
                    and small_box_ratio >= th.small_box_ratio_escalate_fused
                )
            ):
                esc_cfg = DetectionConfig(
                    confidence_threshold=confidence_threshold,
                    iou_threshold=iou_threshold,
                    imgsz=640,
                    max_det=max_det,
                    device=device,
                    processing_mode=processing_mode,
                )
                reason = (
                    f"AUTO escalated (1/{th.max_escalations}): high-res {w}x{h} dense/small-chair scene "
                    f"(probe_count={probe_count}, small_ratio={small_box_ratio:.2f}) -> fused global+tiled."
                )
                tiled_res = self.tiling_service.detect(
                    image_bgr,
                    config=esc_cfg,
                    strategy=DetectionStrategy.FUSED,
                    tile_size=ts,
                    overlap_x=ov,
                    overlap_y=ov,
                    title_prefix="AUTO [FUSED]",
                    annotate=annotate,
                )
                return self._finalize_tiled(
                    tiled_res.output,
                    tiled_res.diagnostics,
                    profile,
                    DetectionStrategy.FUSED,
                    esc_cfg.imgsz,
                    reason,
                    t0,
                )

            # 2) Dense (>=8 regardless of resolution), low-light, or high-res with
            #    small/low-conf/overlapping chairs -> GLOBAL 960.
            escalate_960_reason: Optional[str] = None
            if probe_count >= th.dense_count_escalate_960:
                escalate_960_reason = f"dense probe_count={probe_count} >= {th.dense_count_escalate_960}"
            elif longest >= th.high_res_min_longest_side and (
                low_conf_ratio >= th.low_conf_ratio_escalate
                or small_box_ratio >= th.small_box_ratio_escalate_960
                or overlap_pairs >= 1
            ):
                escalate_960_reason = (
                    f"high-res {w}x{h} with low_conf_ratio={low_conf_ratio:.2f}, "
                    f"small_ratio={small_box_ratio:.2f}, overlaps={overlap_pairs}"
                )
            elif (
                quality.mean_luminance < th.low_light_mean_lum
                and probe_count >= th.min_count_for_low_light_escalate
            ):
                escalate_960_reason = (
                    f"low-light lum={quality.mean_luminance:.1f} < {th.low_light_mean_lum:.1f} "
                    f"with probe_count={probe_count}"
                )

            if escalate_960_reason is not None:
                esc_cfg = DetectionConfig(
                    confidence_threshold=confidence_threshold,
                    iou_threshold=iou_threshold,
                    imgsz=960,
                    max_det=max_det,
                    device=device,
                    processing_mode=processing_mode,
                )
                reason = (
                    f"AUTO escalated (1/{th.max_escalations}): {escalate_960_reason} -> global imgsz=960."
                )
                esc_out = self.detection_service.detect_image(
                    image_bgr, config=esc_cfg, title_prefix="AUTO [GLOBAL-960]", annotate=annotate
                )
                return self._finalize_global(esc_out, profile, 960, reason, t0)

        # Keep fast global result (0 escalations) — REUSE probe_out (no duplicate inference!).
        reason = (
            f"AUTO kept fast global imgsz=640 (0 escalations; probe_count={probe_count}, "
            f"dim={w}x{h}, lum={quality.mean_luminance:.1f}, small_ratio={small_box_ratio:.2f}, "
            f"low_conf_ratio={low_conf_ratio:.2f})."
        )
        if annotate:
            t_ann0 = time.perf_counter()
            pm = probe_out.metadata
            mean_str = f"{pm.mean_confidence * 100:.1f}%" if pm.mean_confidence is not None else "n/a"
            subtitle = (
                f"Mean conf: {mean_str} | Device: {pm.inference_device.upper()} | "
                f"imgsz=640 | conf>={confidence_threshold:.2f} | "
                f"IoU={iou_threshold:.2f} | {pm.inference_time_ms:.1f} ms"
            )
            annotated_img = annotate_chair_detections(
                probe_out.image_bgr,
                pm.detections,
                title_prefix="AUTO [GLOBAL-640]",
                subtitle=subtitle,
                show_banner=True,
            )
            ann_ms = round((time.perf_counter() - t_ann0) * 1000.0, 4)
            final_out = DetectionOutput(
                image_bgr=probe_out.image_bgr,
                annotated_image=annotated_img,
                metadata=pm,
                annotation_time_ms=ann_ms,
            )
        else:
            final_out = probe_out
        return self._finalize_global(final_out, profile, 640, reason, t0)

    @staticmethod
    def _finalize_global(
        out: DetectionOutput,
        profile: DetectionProfile,
        imgsz: int,
        reason: str,
        t0: float,
    ) -> ProfileExecutionResult:
        total_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        meta = out.metadata.model_copy(
            update={
                "requested_profile": profile,
                "selected_strategy": DetectionStrategy.GLOBAL,
                "tiled_used": False,
                "tiles_processed": 0,
                "selection_reason": reason,
                "total_processing_time_ms": total_ms,
                "pre_fusion_count": out.metadata.total_chairs,
                "suppressed_duplicates_count": 0,
            }
        )
        wrapped = DetectionOutput(
            image_bgr=out.image_bgr,
            annotated_image=out.annotated_image,
            metadata=meta,
            annotation_time_ms=out.annotation_time_ms,
        )
        return ProfileExecutionResult(
            output=wrapped,
            requested_profile=profile,
            selected_strategy=DetectionStrategy.GLOBAL,
            actual_imgsz=imgsz,
            tiled_used=False,
            tiles_processed=0,
            selection_reason=reason,
            total_processing_time_ms=total_ms,
            diagnostics=None,
        )

    @staticmethod
    def _finalize_tiled(
        out: DetectionOutput,
        diagnostics: TiledDetectionDiagnostics,
        profile: DetectionProfile,
        strategy: DetectionStrategy,
        imgsz: int,
        reason: str,
        t0: float,
    ) -> ProfileExecutionResult:
        total_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        meta = out.metadata.model_copy(
            update={
                "requested_profile": profile,
                "selected_strategy": strategy,
                "tiled_used": True,
                "tiles_processed": len(diagnostics.tiles),
                "selection_reason": reason,
                "total_processing_time_ms": total_ms,
            }
        )
        wrapped = DetectionOutput(
            image_bgr=out.image_bgr,
            annotated_image=out.annotated_image,
            metadata=meta,
            annotation_time_ms=out.annotation_time_ms,
        )
        return ProfileExecutionResult(
            output=wrapped,
            requested_profile=profile,
            selected_strategy=strategy,
            actual_imgsz=imgsz,
            tiled_used=True,
            tiles_processed=len(diagnostics.tiles),
            selection_reason=reason,
            total_processing_time_ms=total_ms,
            diagnostics=diagnostics,
        )
