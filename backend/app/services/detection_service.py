"""Core chair detection engine built on Ultralytics YOLO11n.

Accepts validated 3-channel BGR images only (never grayscale or edge maps as
primary YOLO input), filters strictly to COCO class ``chair`` (ID 56), rejects
non-finite/degenerate boxes, clips coordinates cleanly, maps detections back to
normalized original image space without double-scaling, assigns deterministic
chair numbers, and renders annotated copies.
"""

from __future__ import annotations

import math
import time
from typing import List, Optional

import numpy as np

from app.core.config import DetectionDefaults
from app.core.exceptions import DetectionError
from app.schemas.detection import (
    DetectionConfig,
    DetectionOutput,
    DetectionResultSchema,
)
from app.schemas.preprocessing import CoordinateTransformSchema, ImageDimensionsSchema
from app.services.model_service import ModelService
from app.utils.bounding_boxes import clip_bbox, map_bbox_to_original
from app.utils.chair_counter import RawChairDetection, count_and_number_chairs
from app.utils.visualization import annotate_chair_detections


def _extract_raw_detections(
    results: object,
    chair_class_id: int,
    chair_class_name: str,
    conf_threshold: float,
    img_w: int,
    img_h: int,
    *,
    min_side_px: float = DetectionDefaults.min_box_side_px,
    coordinate_transform: Optional[CoordinateTransformSchema] = None,
) -> tuple[List[RawChairDetection], int, int]:
    """Extract, validate, clip, and optionally remap chair detections.

    NOTE: Ultralytics ``model.predict(source=bgr_array, ...)`` automatically
    handles internal letterboxing and returns ``boxes.xyxy`` in the exact pixel
    coordinate frame of the input ``image_bgr``. We therefore never undo YOLO's
    internal letterbox manually; we only apply ``coordinate_transform`` once if
    our Phase 2 preprocessing externally resized the image before inference.

    Returns:
        ``(accepted_detections, rejected_invalid_count, raw_total_boxes)``
    """
    if not results:
        return [], 0, 0

    first = results[0] if isinstance(results, (list, tuple)) else results
    boxes = getattr(first, "boxes", None)
    if boxes is None or getattr(boxes, "xyxy", None) is None or len(boxes.xyxy) == 0:
        return [], 0, 0

    xyxy_arr = boxes.xyxy
    conf_arr = boxes.conf
    cls_arr = boxes.cls

    if hasattr(xyxy_arr, "detach"):
        xyxy_arr = xyxy_arr.detach().cpu().numpy()
    if hasattr(conf_arr, "detach"):
        conf_arr = conf_arr.detach().cpu().numpy()
    if hasattr(cls_arr, "detach"):
        cls_arr = cls_arr.detach().cpu().numpy()

    xyxy_np = np.asarray(xyxy_arr, dtype=np.float64)
    conf_np = np.asarray(conf_arr, dtype=np.float64).reshape(-1)
    cls_np = np.asarray(cls_arr, dtype=np.float64).reshape(-1)

    raw_total = len(xyxy_np)
    accepted: List[RawChairDetection] = []
    rejected = 0

    for i in range(raw_total):
        if i >= len(conf_np) or i >= len(cls_np):
            rejected += 1
            continue

        cid_f = float(cls_np[i])
        conf = float(conf_np[i])
        if not (math.isfinite(cid_f) and math.isfinite(conf)):
            rejected += 1
            continue

        cid = int(round(cid_f))
        # Strict COCO chair class filtering (defensive even with Ultralytics classes=[56]).
        if cid != chair_class_id:
            continue

        if conf < conf_threshold or conf < 0.0 or conf > 1.0:
            continue

        coords = xyxy_np[i]
        if len(coords) != 4 or not all(math.isfinite(float(v)) for v in coords):
            rejected += 1
            continue

        clipped = clip_bbox(coords, img_w, img_h, min_side_px=min_side_px)
        if clipped is None:
            rejected += 1
            continue

        # Map back to EXIF-normalized original coordinates exactly once if resized.
        if coordinate_transform is not None and coordinate_transform.resized:
            mapped = map_bbox_to_original(
                clipped, coordinate_transform, min_side_px=min_side_px
            )
            if mapped is None:
                rejected += 1
                continue
            final_box = mapped
        else:
            final_box = clipped

        accepted.append(
            RawChairDetection(
                class_id=chair_class_id,
                class_name=chair_class_name,
                confidence=conf,
                x1=final_box[0],
                y1=final_box[1],
                x2=final_box[2],
                y2=final_box[3],
            )
        )

    return accepted, rejected, raw_total


class DetectionService:
    """Reusable YOLO11n chair detection, counting, and visualization service."""

    def __init__(
        self,
        model_service: Optional[ModelService] = None,
        defaults: Optional[DetectionDefaults] = None,
    ) -> None:
        self.defaults = defaults or DetectionDefaults()
        self.model_service = model_service or ModelService(
            weights_path=self.defaults.weights_path,
            chair_class_id=self.defaults.coco_chair_class_id,
            chair_class_name=self.defaults.chair_class_name,
        )

    def detect_image(
        self,
        image_bgr: np.ndarray,
        config: Optional[DetectionConfig] = None,
        *,
        coordinate_transform: Optional[CoordinateTransformSchema] = None,
        annotation_base_image: Optional[np.ndarray] = None,
        title_prefix: Optional[str] = None,
        annotate: bool = True,
    ) -> DetectionOutput:
        """Detect, count, number, and annotate chairs in a 3-channel BGR image.

        Args:
            image_bgr: 3-channel uint8 BGR image fed to YOLO11n (must NOT be
                grayscale or an edge map).
            config: Validated detection configuration.
            coordinate_transform: Optional transform metadata if ``image_bgr``
                was externally resized from a normalized original photograph.
                Detections are mapped back to the original image dimensions
                without double-scaling.
            annotation_base_image: Optional BGR image to draw mapped boxes onto
                (defaults to ``image_bgr`` if no coordinate remapping occurs).
            title_prefix: Optional label prefix for the annotation banner.
            annotate: Whether to render bounding boxes and labels.
        """
        if (
            image_bgr is None
            or not isinstance(image_bgr, np.ndarray)
            or image_bgr.size == 0
            or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3
        ):
            raise DetectionError(
                "DetectionService requires a non-empty 3-channel BGR uint8 image. "
                "Grayscale, Canny, or morphological edge maps cannot be used as primary YOLO input."
            )

        cfg = config or DetectionConfig()
        img_h, img_w = image_bgr.shape[:2]

        # Ensure contiguous uint8 BGR array without mutating caller's data.
        work_bgr = np.ascontiguousarray(image_bgr, dtype=np.uint8)

        pred = self.model_service.predict(
            image_bgr=work_bgr,
            conf=cfg.confidence_threshold,
            iou=cfg.iou_threshold,
            imgsz=cfg.imgsz,
            max_det=cfg.max_det,
            device_preference=cfg.device,
        )

        warnings: List[str] = []
        if pred.warning:
            warnings.append(pred.warning)

        raw_dets, rejected_invalid, raw_total = _extract_raw_detections(
            results=pred.results,
            chair_class_id=self.model_service.chair_class_id,
            chair_class_name=self.defaults.chair_class_name,
            conf_threshold=cfg.confidence_threshold,
            img_w=img_w,
            img_h=img_h,
            min_side_px=self.defaults.min_box_side_px,
            coordinate_transform=coordinate_transform,
        )

        max_det_reached = raw_total >= cfg.max_det
        if max_det_reached:
            warnings.append(
                f"Maximum detection limit ({cfg.max_det}) reached; the chair count may have been truncated."
            )
        if rejected_invalid > 0:
            warnings.append(
                f"Rejected {rejected_invalid} invalid or degenerate detection(s)."
            )

        # Output coordinate space matches either original (when remapped) or input image.
        if coordinate_transform is not None and coordinate_transform.resized:
            out_w = coordinate_transform.original_width
            out_h = coordinate_transform.original_height
        else:
            out_w, out_h = img_w, img_h

        summary = count_and_number_chairs(
            raw_dets,
            image_width=out_w,
            image_height=out_h,
            row_tolerance_factor=self.defaults.row_grouping_tolerance_factor,
        )

        # Annotation step
        draw_base = (
            annotation_base_image
            if annotation_base_image is not None
            else work_bgr
        )
        t_ann0 = time.perf_counter()
        if annotate:
            mean_str = (
                f"{summary.mean_confidence * 100:.1f}%"
                if summary.mean_confidence is not None
                else "n/a"
            )
            subtitle = (
                f"Mean conf: {mean_str} | Device: {pred.actual_device.upper()} | "
                f"imgsz={cfg.imgsz} | conf>={cfg.confidence_threshold:.2f} | "
                f"IoU={cfg.iou_threshold:.2f} | {pred.inference_time_ms:.1f} ms"
            )
            annotated = annotate_chair_detections(
                draw_base,
                summary.detections,
                title_prefix=title_prefix,
                subtitle=subtitle,
                show_banner=True,
            )
        else:
            annotated = draw_base.copy()
        annotation_time_ms = round((time.perf_counter() - t_ann0) * 1000.0, 4)

        metadata = DetectionResultSchema(
            total_chairs=summary.total_chairs,
            min_confidence=summary.min_confidence,
            max_confidence=summary.max_confidence,
            mean_confidence=summary.mean_confidence,
            detections=summary.detections,
            inference_device=pred.actual_device,
            requested_device=cfg.device,
            detection_config=cfg,
            image_dimensions=ImageDimensionsSchema(width=out_w, height=out_h),
            inference_time_ms=pred.inference_time_ms,
            rejected_invalid_detections=rejected_invalid,
            max_det_reached=max_det_reached,
            warnings=warnings,
            coordinate_transform=coordinate_transform,
        )

        return DetectionOutput(
            image_bgr=draw_base.copy(),
            annotated_image=annotated,
            metadata=metadata,
            annotation_time_ms=annotation_time_ms,
        )
