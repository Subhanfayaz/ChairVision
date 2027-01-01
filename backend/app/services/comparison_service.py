"""Service for comparing Original vs. DIP-Enhanced YOLO11n chair detection.

Runs independent detections on both images using identical model weights,
confidence threshold, NMS IoU threshold, inference resolution, and max_det.
Supports an optional ``controlled_same_size=True`` mode where both inputs are
externally resized identically so enhancement effects can be separated cleanly
from resizing effects.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from app.core.config import PreprocessingConfig, ProcessingMode
from app.schemas.comparison import ComparisonOutput, ComparisonResultSchema
from app.schemas.detection import DetectionConfig
from app.schemas.preprocessing import CoordinateTransformSchema
from app.services.detection_service import DetectionService
from app.services.preprocessing_service import PreprocessingService
from app.utils.image_filters import resize_aspect_ratio
from app.utils.visualization import build_side_by_side_comparison


class ComparisonService:
    """Runs and summarizes Original vs. DIP-Enhanced detection comparisons."""

    def __init__(
        self,
        preprocessing_service: Optional[PreprocessingService] = None,
        detection_service: Optional[DetectionService] = None,
    ) -> None:
        self.preprocessing_service = preprocessing_service or PreprocessingService()
        self.detection_service = detection_service or DetectionService()

    def compare_file(
        self,
        image_path: Union[str, Path],
        detection_config: Optional[DetectionConfig] = None,
        *,
        controlled_same_size: bool = False,
    ) -> ComparisonOutput:
        """Validate, preprocess, detect, and compare on an image file path."""
        t_start = time.perf_counter()
        cfg = detection_config or DetectionConfig()

        # Run DIP preprocessing in requested mode (validates, EXIF-normalizes, enhances).
        prep_res = self.preprocessing_service.process_file(
            image_path, mode=cfg.processing_mode
        )
        return self._compare_from_preprocessed(
            prep_res=prep_res,
            cfg=cfg,
            controlled_same_size=controlled_same_size,
            t_start=t_start,
        )

    def compare_bytes(
        self,
        image_bytes: Union[bytes, bytearray],
        detection_config: Optional[DetectionConfig] = None,
        *,
        controlled_same_size: bool = False,
    ) -> ComparisonOutput:
        """Validate, preprocess, detect, and compare on raw uploaded image bytes."""
        t_start = time.perf_counter()
        cfg = detection_config or DetectionConfig()
        prep_res = self.preprocessing_service.process_bytes(
            image_bytes, mode=cfg.processing_mode
        )
        return self._compare_from_preprocessed(
            prep_res=prep_res,
            cfg=cfg,
            controlled_same_size=controlled_same_size,
            t_start=t_start,
        )

    def _compare_from_preprocessed(
        self,
        prep_res,
        cfg: DetectionConfig,
        controlled_same_size: bool,
        t_start: float,
    ) -> ComparisonOutput:
        pm = prep_res.metadata
        warnings: List[str] = list(pm.warnings)
        ct = pm.coordinate_transform

        # Original input: optionally resize identically for controlled enhancement-only ablation.
        orig_input = prep_res.original_image
        orig_ct: Optional[CoordinateTransformSchema] = None
        if controlled_same_size and ct.resized:
            max_dim = self.preprocessing_service.config.algorithms.max_dimension
            rr = resize_aspect_ratio(orig_input, max_dimension=max_dim)
            orig_input = rr.image
            orig_ct = CoordinateTransformSchema(
                original_width=rr.original_width,
                original_height=rr.original_height,
                processed_width=rr.processed_width,
                processed_height=rr.processed_height,
                scale_x=round(rr.scale_x, 8),
                scale_y=round(rr.scale_y, 8),
                inverse_scale_x=round(rr.original_width / float(rr.processed_width), 8),
                inverse_scale_y=round(rr.original_height / float(rr.processed_height), 8),
                exif_orientation=ct.exif_orientation,
                exif_transposed=ct.exif_transposed,
                resized=rr.resized,
            )

        orig_det = self.detection_service.detect_image(
            image_bgr=orig_input,
            config=cfg,
            coordinate_transform=orig_ct,
            annotation_base_image=prep_res.original_image,
            title_prefix="ORIGINAL" if not controlled_same_size else "ORIGINAL (SAME SIZE)",
            annotate=True,
        )

        # Enhanced detection runs on 3-channel BGR enhanced_image; map boxes back to original space.
        enh_det = self.detection_service.detect_image(
            image_bgr=prep_res.enhanced_image,
            config=cfg,
            coordinate_transform=ct,
            annotation_base_image=prep_res.original_image if ct.resized else prep_res.enhanced_image,
            title_prefix=f"ENHANCED [{pm.selected_mode.value.upper()}]",
            annotate=True,
        )

        if ct.resized and not controlled_same_size:
            warnings.append(
                f"DIP preprocessing resized image from {pm.original_dimensions.width}x{pm.original_dimensions.height} "
                f"to {pm.processed_dimensions.width}x{pm.processed_dimensions.height}; count/confidence "
                "differences may reflect both resizing and enhancement. Use controlled_same_size=True to isolate enhancement."
            )

        warnings.extend(orig_det.metadata.warnings)
        warnings.extend(enh_det.metadata.warnings)

        # Differences
        count_diff = enh_det.metadata.total_chairs - orig_det.metadata.total_chairs
        if (
            orig_det.metadata.mean_confidence is not None
            and enh_det.metadata.mean_confidence is not None
        ):
            mean_conf_diff: Optional[float] = round(
                enh_det.metadata.mean_confidence - orig_det.metadata.mean_confidence, 6
            )
        else:
            mean_conf_diff = None

        t_vis0 = time.perf_counter()
        o_mean_txt = (
            f"{orig_det.metadata.mean_confidence * 100:.1f}%"
            if orig_det.metadata.mean_confidence is not None
            else "n/a"
        )
        e_mean_txt = (
            f"{enh_det.metadata.mean_confidence * 100:.1f}%"
            if enh_det.metadata.mean_confidence is not None
            else "n/a"
        )
        summary_text = (
            f"Mode: {pm.selected_mode.value.upper()} | "
            f"Count: {orig_det.metadata.total_chairs} -> {enh_det.metadata.total_chairs} ({count_diff:+d}) | "
            f"Mean conf: {o_mean_txt} -> {e_mean_txt} | "
            f"Applied DIP: {', '.join(pm.applied_algorithms)} | "
            f"DIP: {pm.total_processing_time_ms:.1f}ms"
        )
        comparison_img = build_side_by_side_comparison(
            orig_det.annotated_image,
            enh_det.annotated_image,
            summary_text=summary_text,
        )
        vis_ms = (time.perf_counter() - t_vis0) * 1000.0
        total_annotation_ms = round(
            orig_det.annotation_time_ms + enh_det.annotation_time_ms + vis_ms, 4
        )
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 4)

        schema = ComparisonResultSchema(
            processing_mode=pm.selected_mode,
            detection_config=cfg,
            controlled_same_size=controlled_same_size,
            preprocessing_resized_image=ct.resized,
            original_dimensions=pm.original_dimensions,
            enhanced_dimensions=pm.processed_dimensions,
            coordinate_transform=ct,
            applied_algorithms=pm.applied_algorithms,
            algorithm_parameters=pm.algorithm_parameters,
            original_quality=pm.original_quality,
            enhanced_quality=pm.enhanced_quality,
            original_count=orig_det.metadata.total_chairs,
            enhanced_count=enh_det.metadata.total_chairs,
            count_difference=count_diff,
            original_min_confidence=orig_det.metadata.min_confidence,
            original_max_confidence=orig_det.metadata.max_confidence,
            original_mean_confidence=orig_det.metadata.mean_confidence,
            enhanced_min_confidence=enh_det.metadata.min_confidence,
            enhanced_max_confidence=enh_det.metadata.max_confidence,
            enhanced_mean_confidence=enh_det.metadata.mean_confidence,
            mean_confidence_difference=mean_conf_diff,
            dip_preprocessing_time_ms=pm.total_processing_time_ms,
            original_inference_time_ms=orig_det.metadata.inference_time_ms,
            enhanced_inference_time_ms=enh_det.metadata.inference_time_ms,
            annotation_time_ms=total_annotation_ms,
            total_processing_time_ms=total_ms,
            original_detection=orig_det.metadata,
            enhanced_detection=enh_det.metadata,
            warnings=warnings,
        )

        return ComparisonOutput(
            original_image=prep_res.original_image,
            enhanced_image=prep_res.enhanced_image,
            original_annotated=orig_det.annotated_image,
            enhanced_annotated=enh_det.annotated_image,
            comparison_image=comparison_img,
            metadata=schema,
        )
