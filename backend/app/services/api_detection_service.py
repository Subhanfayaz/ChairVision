"""Orchestration service connecting FastAPI endpoints to Phase 2–4 services."""

from __future__ import annotations

import time
from typing import List, Optional

from app.core.config import (
    ALLOWED_IMAGE_SIZES,
    DetectionProfile,
    DetectionStrategy,
    ProcessingMode,
)
from app.core.error_handlers import APIError
from app.core.settings import APISettings
from app.schemas.api_responses import (
    APIDetectionItemSchema,
    BBoxXYXYSchema,
    CompareAPIResponseSchema,
    CompareImagesSchema,
    ConfidenceStatsSchema,
    DetectAPIResponseSchema,
    DetectionImagesSchema,
    DetectionProcessingInfoSchema,
    DetectionResultBlockSchema,
    DetectionTimingsSchema,
    ImageInformationSchema,
    NormalizedBBoxOutSchema,
    PreprocessAPIResponseSchema,
    PreprocessImagesSchema,
)
from app.schemas.detection import DetectionConfig, DetectionResultSchema
from app.services.comparison_service import ComparisonService
from app.services.detection_service import DetectionService
from app.services.preprocessing_service import PreprocessingService
from app.services.profile_service import ProfileDetectionService
from app.services.tiling_service import TiledDetectionService
from app.utils.image_encoding import encode_image_to_base64, normalize_output_format
from app.utils.image_filters import resize_aspect_ratio
from app.utils.visualization import (
    build_side_by_side_comparison,
    draw_fusion_diagnostic,
    draw_tile_grid_diagnostic,
)


def _to_result_block(meta: DetectionResultSchema) -> DetectionResultBlockSchema:
    items = [
        APIDetectionItemSchema(
            id=d.chair_id,
            chair_number=d.chair_number,
            class_id=d.class_id,
            class_name=d.class_name,
            confidence=float(d.confidence),
            bbox=BBoxXYXYSchema(
                x1=float(d.x1),
                y1=float(d.y1),
                x2=float(d.x2),
                y2=float(d.y2),
                width=float(d.width),
                height=float(d.height),
                center_x=float(d.center_x),
                center_y=float(d.center_y),
            ),
            normalized_bbox=NormalizedBBoxOutSchema(
                x1=float(d.normalized_bbox.x1),
                y1=float(d.normalized_bbox.y1),
                x2=float(d.normalized_bbox.x2),
                y2=float(d.normalized_bbox.y2),
                width=float(d.normalized_bbox.width),
                height=float(d.normalized_bbox.height),
                center_x=float(d.normalized_bbox.center_x),
                center_y=float(d.normalized_bbox.center_y),
            ),
        )
        for d in meta.detections
    ]
    return DetectionResultBlockSchema(
        total_chairs=len(items),
        detections=items,
        confidence_statistics=ConfidenceStatsSchema(
            minimum=meta.min_confidence,
            maximum=meta.max_confidence,
            mean=meta.mean_confidence,
        ),
    )


def _validate_request_params(
    confidence: float,
    iou: float,
    output_format: str,
    output_quality: int,
    imgsz: Optional[int] = None,
) -> None:
    if not (0.10 <= confidence <= 0.90):
        raise APIError(
            "confidence must be between 0.10 and 0.90.",
            code="INVALID_CONFIGURATION",
            status_code=422,
        )
    if not (0.10 <= iou <= 0.90):
        raise APIError(
            "iou must be between 0.10 and 0.90.",
            code="INVALID_CONFIGURATION",
            status_code=422,
        )
    normalize_output_format(output_format)
    if not (1 <= output_quality <= 100):
        raise APIError(
            "output_quality must be between 1 and 100.",
            code="INVALID_CONFIGURATION",
            status_code=422,
        )
    if imgsz is not None and imgsz not in ALLOWED_IMAGE_SIZES:
        allowed = ", ".join(str(s) for s in ALLOWED_IMAGE_SIZES)
        raise APIError(
            f"Unsupported imgsz={imgsz}. Allowed values: {allowed}.",
            code="INVALID_CONFIGURATION",
            status_code=422,
        )


class APIDetectionService:
    """Thread-safe synchronous business logic wrapped by async FastAPI routes."""

    def __init__(
        self,
        settings: APISettings,
        preprocessing_service: PreprocessingService,
        detection_service: DetectionService,
        tiling_service: TiledDetectionService,
        profile_service: ProfileDetectionService,
        comparison_service: ComparisonService,
    ) -> None:
        self.settings = settings
        self.preprocessing_service = preprocessing_service
        self.detection_service = detection_service
        self.tiling_service = tiling_service
        self.profile_service = profile_service
        self.comparison_service = comparison_service

    def _encode_checked(self, image, output_format: str, output_quality: int, running_bytes: List[int]):
        enc = encode_image_to_base64(
            image,
            output_format=output_format,
            quality=output_quality,
            max_dimension=self.settings.max_output_image_dimension,
            max_bytes=self.settings.max_response_image_bytes,
        )
        running_bytes[0] += enc.byte_size
        if running_bytes[0] > self.settings.max_response_image_bytes * 2:
            raise APIError(
                "Combined encoded output images exceed response payload budget. "
                "Disable extra image outputs or lower output_quality.",
                code="RESPONSE_TOO_LARGE",
                status_code=413,
            )
        return enc

    def run_detect(
        self,
        image_bytes: bytes,
        *,
        request_id: str,
        profile: DetectionProfile,
        dip_mode: ProcessingMode,
        confidence: float,
        iou: float,
        imgsz: Optional[int],
        include_annotated_image: bool,
        include_enhanced_image: bool,
        include_original_image: bool,
        include_diagnostics: bool,
        output_format: str,
        output_quality: int,
    ) -> DetectAPIResponseSchema:
        _validate_request_params(confidence, iou, output_format, output_quality, imgsz)
        t_total0 = time.perf_counter()

        # Preprocess WITHOUT forcing 1280 downscale for HIGH_ACCURACY/AUTO native-res tiling.
        # Only run Phase 2 enhancement/quality analysis on the image directly when tiled is possible;
        # resize is handled cleanly inside global runs when needed.
        t_val0 = time.perf_counter()
        orig_prep = self.preprocessing_service.process_bytes(
            image_bytes,
            mode=ProcessingMode.ORIGINAL,
        )
        val_ms = orig_prep.metadata.algorithm_timings_ms.get(
            "validate_and_decode", round((time.perf_counter() - t_val0) * 1000.0, 4)
        )

        # Run requested DIP enhancement WITHOUT shrinking native high-res pixels
        # (so tiled inference preserves full small-chair detail).
        t_dip0 = time.perf_counter()
        if dip_mode == ProcessingMode.ORIGINAL:
            work_bgr = orig_prep.original_image
            applied_algs = ["none"]
            enh_quality = orig_prep.metadata.original_quality
            warnings: List[str] = list(orig_prep.metadata.warnings)
            dip_ms = 0.0
        else:
            no_resize_cfg = self.preprocessing_service.config.__class__(
                validation=self.preprocessing_service.config.validation,
                quality=self.preprocessing_service.config.quality,
                algorithms=self.preprocessing_service.config.algorithms,
                enable_resize=False,
                default_mode=dip_mode,
            )
            enh_service = PreprocessingService(config=no_resize_cfg)
            enh_prep = enh_service.process_array(orig_prep.original_image, mode=dip_mode)
            work_bgr = enh_prep.enhanced_image
            applied_algs = enh_prep.metadata.applied_algorithms
            enh_quality = enh_prep.metadata.enhanced_quality
            warnings = list(orig_prep.metadata.warnings) + list(enh_prep.metadata.warnings)
            dip_ms = round((time.perf_counter() - t_dip0) * 1000.0, 4)

        # Run profile-based detection (or explicit imgsz override when requested).
        if imgsz is not None and profile in (DetectionProfile.FAST, DetectionProfile.BALANCED):
            det_cfg = DetectionConfig(
                confidence_threshold=confidence,
                iou_threshold=iou,
                imgsz=imgsz,
                max_det=self.settings.default_max_det,
                device=self.settings.inference_device,
                processing_mode=dip_mode,
            )
            det_out = self.detection_service.detect_image(
                work_bgr,
                config=det_cfg,
                title_prefix=f"{profile.value.upper()} [IMGSZ={imgsz}]",
                annotate=include_annotated_image,
            )
            sel_strategy = DetectionStrategy.GLOBAL
            actual_imgsz = imgsz
            tiled_used = False
            tiles_processed = 0
            reason = (
                f"Profile '{profile.value}' with explicit imgsz={imgsz} override "
                f"(global YOLO11n inference)."
            )
            fusion_ms = 0.0
            diagnostics = None
            out_obj = det_out
        else:
            prof_res = self.profile_service.detect_with_profile(
                work_bgr,
                profile=profile,
                confidence_threshold=confidence,
                iou_threshold=iou,
                max_det=self.settings.default_max_det,
                device=self.settings.inference_device,
                processing_mode=dip_mode,
                tile_size=self.settings.tile_size,
                overlap=self.settings.tile_overlap,
                annotate=include_annotated_image,
            )
            sel_strategy = prof_res.selected_strategy
            actual_imgsz = prof_res.actual_imgsz
            tiled_used = prof_res.tiled_used
            tiles_processed = prof_res.tiles_processed
            reason = prof_res.selection_reason
            fusion_ms = prof_res.diagnostics.fusion_time_ms if prof_res.diagnostics else 0.0
            diagnostics = prof_res.diagnostics
            out_obj = prof_res.output

        warnings.extend(out_obj.metadata.warnings)

        # Encode requested images cleanly (no EXIF, bounded bytes).
        t_enc0 = time.perf_counter()
        running_bytes = [0]
        enc_ann = (
            self._encode_checked(out_obj.annotated_image, output_format, output_quality, running_bytes)
            if include_annotated_image
            else None
        )
        enc_enh = (
            self._encode_checked(work_bgr, output_format, output_quality, running_bytes)
            if include_enhanced_image
            else None
        )
        enc_orig = (
            self._encode_checked(orig_prep.original_image, output_format, output_quality, running_bytes)
            if include_original_image
            else None
        )
        enc_dtiles = None
        enc_dfusion = None
        if include_diagnostics and diagnostics and diagnostics.tiles:
            diag_t = draw_tile_grid_diagnostic(
                work_bgr, diagnostics.tiles, out_obj.metadata.detections
            )
            diag_f = draw_fusion_diagnostic(
                work_bgr, out_obj.metadata.detections, diagnostics.suppressed_boxes
            )
            enc_dtiles = self._encode_checked(diag_t, output_format, output_quality, running_bytes)
            enc_dfusion = self._encode_checked(diag_f, output_format, output_quality, running_bytes)
        enc_ms = round((time.perf_counter() - t_enc0) * 1000.0, 4)

        total_ms = round((time.perf_counter() - t_total0) * 1000.0, 4)
        dm = out_obj.metadata

        return DetectAPIResponseSchema(
            request_id=request_id,
            api_version=self.settings.api_version,
            result=_to_result_block(dm),
            processing=DetectionProcessingInfoSchema(
                requested_profile=profile.value,
                selected_strategy=sel_strategy.value,
                inference_resolution=actual_imgsz,
                tiled_inference=tiled_used,
                tiles_processed=tiles_processed,
                selection_reason=reason,
                dip_mode=dip_mode.value,
                applied_algorithms=applied_algs,
                device=dm.inference_device,
                pre_fusion_count=dm.pre_fusion_count,
                suppressed_duplicates_count=dm.suppressed_duplicates_count,
            ),
            image_information=ImageInformationSchema(
                original_width=orig_prep.metadata.original_dimensions.width,
                original_height=orig_prep.metadata.original_dimensions.height,
                processed_width=work_bgr.shape[1],
                processed_height=work_bgr.shape[0],
                exif_orientation=orig_prep.metadata.coordinate_transform.exif_orientation,
                annotated_includes_banner=include_annotated_image,
                coordinate_reference="original_normalized_image",
            ),
            quality=enh_quality,
            timings_ms=DetectionTimingsSchema(
                validation=round(val_ms, 4),
                preprocessing=round(dip_ms, 4),
                inference=round(dm.inference_time_ms, 4),
                fusion=round(fusion_ms, 4),
                annotation=round(out_obj.annotation_time_ms, 4),
                encoding=enc_ms,
                total=total_ms,
            ),
            images=DetectionImagesSchema(
                annotated=enc_ann,
                enhanced=enc_enh,
                original=enc_orig,
                diagnostic_tiles=enc_dtiles,
                diagnostic_fusion=enc_dfusion,
            ),
            warnings=warnings,
        )

    def run_compare(
        self,
        image_bytes: bytes,
        *,
        request_id: str,
        profile: DetectionProfile,
        dip_mode: ProcessingMode,
        confidence: float,
        iou: float,
        same_size: bool,
        include_images: bool,
        output_format: str,
        output_quality: int,
    ) -> CompareAPIResponseSchema:
        """Compare original vs DIP-enhanced detection using a LOCKED strategy."""
        _validate_request_params(confidence, iou, output_format, output_quality)
        t_total0 = time.perf_counter()

        # 1. Decode & validate original normalized image.
        orig_prep = self.preprocessing_service.process_bytes(
            image_bytes, mode=ProcessingMode.ORIGINAL
        )
        orig_bgr = orig_prep.original_image

        # 2. Preprocess enhanced image (same_size=True controls resize identically).
        enh_cfg = self.preprocessing_service.config.__class__(
            validation=self.preprocessing_service.config.validation,
            quality=self.preprocessing_service.config.quality,
            algorithms=self.preprocessing_service.config.algorithms,
            enable_resize=same_size,
            default_mode=dip_mode,
        )
        enh_service = PreprocessingService(config=enh_cfg)
        t_dip0 = time.perf_counter()
        enh_prep = enh_service.process_array(orig_bgr, mode=dip_mode)
        dip_ms = round((time.perf_counter() - t_dip0) * 1000.0, 4)

        enh_bgr = enh_prep.enhanced_image
        if same_size and enh_prep.metadata.coordinate_transform.resized:
            orig_work = resize_aspect_ratio(
                orig_bgr, max_dimension=self.preprocessing_service.config.algorithms.max_dimension
            ).image
        else:
            orig_work = orig_bgr

        # 3. Resolve strategy ONCE on original image and LOCK it for both runs.
        orig_prof = self.profile_service.detect_with_profile(
            orig_work,
            profile=profile,
            confidence_threshold=confidence,
            iou_threshold=iou,
            max_det=self.settings.default_max_det,
            device=self.settings.inference_device,
            processing_mode=dip_mode,
            tile_size=self.settings.tile_size,
            overlap=self.settings.tile_overlap,
            annotate=include_images,
        )
        locked_strategy = orig_prof.selected_strategy
        locked_imgsz = orig_prof.actual_imgsz

        locked_cfg = DetectionConfig(
            confidence_threshold=confidence,
            iou_threshold=iou,
            imgsz=locked_imgsz,
            max_det=self.settings.default_max_det,
            device=self.settings.inference_device,
            processing_mode=dip_mode,
        )

        # 4. Run EXACT SAME locked strategy & imgsz on enhanced image.
        if locked_strategy in (DetectionStrategy.TILED, DetectionStrategy.FUSED):
            enh_tiled = self.tiling_service.detect(
                enh_bgr,
                config=locked_cfg,
                strategy=locked_strategy,
                tile_size=self.settings.tile_size,
                overlap_x=self.settings.tile_overlap,
                overlap_y=self.settings.tile_overlap,
                title_prefix=f"ENHANCED [{dip_mode.value.upper()}]",
                annotate=include_images,
            )
            enh_out = enh_tiled.output
            tiles_processed = len(enh_tiled.diagnostics.tiles)
            tiled_used = True
        else:
            enh_out = self.detection_service.detect_image(
                enh_bgr,
                config=locked_cfg,
                title_prefix=f"ENHANCED [{dip_mode.value.upper()}]",
                annotate=include_images,
            )
            tiles_processed = 0
            tiled_used = False

        orig_out = orig_prof.output
        orig_block = _to_result_block(orig_out.metadata)
        enh_block = _to_result_block(enh_out.metadata)
        count_diff = enh_block.total_chairs - orig_block.total_chairs
        if (
            orig_block.confidence_statistics.mean is not None
            and enh_block.confidence_statistics.mean is not None
        ):
            mean_diff: Optional[float] = round(
                enh_block.confidence_statistics.mean - orig_block.confidence_statistics.mean, 6
            )
        else:
            mean_diff = None

        t_enc0 = time.perf_counter()
        running_bytes = [0]
        enc_oa = enc_ea = enc_sbs = None
        if include_images:
            sbs = build_side_by_side_comparison(
                orig_out.annotated_image,
                enh_out.annotated_image,
                summary_text=(
                    f"Locked: {locked_strategy.value}/{locked_imgsz} | Mode: {dip_mode.value} | "
                    f"Count: {orig_block.total_chairs} -> {enh_block.total_chairs} ({count_diff:+d})"
                ),
            )
            enc_oa = self._encode_checked(orig_out.annotated_image, output_format, output_quality, running_bytes)
            enc_ea = self._encode_checked(enh_out.annotated_image, output_format, output_quality, running_bytes)
            enc_sbs = self._encode_checked(sbs, output_format, output_quality, running_bytes)
        enc_ms = round((time.perf_counter() - t_enc0) * 1000.0, 4)

        total_ms = round((time.perf_counter() - t_total0) * 1000.0, 4)
        warnings = list(orig_prep.metadata.warnings) + list(enh_prep.metadata.warnings)
        warnings.extend(orig_out.metadata.warnings)
        warnings.extend(enh_out.metadata.warnings)

        return CompareAPIResponseSchema(
            request_id=request_id,
            api_version=self.settings.api_version,
            locked_strategy=locked_strategy.value,
            controlled_same_size=same_size,
            inference_resolution=locked_imgsz,
            tiled_inference=tiled_used,
            tiles_processed=tiles_processed,
            dip_mode=dip_mode.value,
            applied_algorithms=enh_prep.metadata.applied_algorithms,
            original_count=orig_block.total_chairs,
            enhanced_count=enh_block.total_chairs,
            count_difference=count_diff,
            original_confidence_statistics=orig_block.confidence_statistics,
            enhanced_confidence_statistics=enh_block.confidence_statistics,
            mean_confidence_difference=mean_diff,
            original_result=orig_block,
            enhanced_result=enh_block,
            original_quality=orig_prep.metadata.original_quality,
            enhanced_quality=enh_prep.metadata.enhanced_quality,
            image_information=ImageInformationSchema(
                original_width=orig_prep.metadata.original_dimensions.width,
                original_height=orig_prep.metadata.original_dimensions.height,
                processed_width=enh_bgr.shape[1],
                processed_height=enh_bgr.shape[0],
                exif_orientation=orig_prep.metadata.coordinate_transform.exif_orientation,
                annotated_includes_banner=include_images,
                coordinate_reference="original_normalized_image",
            ),
            timings_ms={
                "preprocessing": dip_ms,
                "original_inference": round(orig_out.metadata.inference_time_ms, 4),
                "enhanced_inference": round(enh_out.metadata.inference_time_ms, 4),
                "annotation": round(orig_out.annotation_time_ms + enh_out.annotation_time_ms, 4),
                "encoding": enc_ms,
                "total": total_ms,
            },
            images=CompareImagesSchema(
                original_annotated=enc_oa,
                enhanced_annotated=enc_ea,
                side_by_side=enc_sbs,
            ),
            warnings=warnings,
        )

    def run_preprocess(
        self,
        image_bytes: bytes,
        *,
        request_id: str,
        dip_mode: ProcessingMode,
        include_enhanced_image: bool,
        include_edge_images: bool,
        include_histograms: bool,
        output_format: str,
        output_quality: int,
    ) -> PreprocessAPIResponseSchema:
        """Run Phase 2 DIP preprocessing ONLY (never invokes YOLO11n)."""
        normalize_output_format(output_format)
        if not (1 <= output_quality <= 100):
            raise APIError(
                "output_quality must be between 1 and 100.",
                code="INVALID_CONFIGURATION",
                status_code=422,
            )

        prep = self.preprocessing_service.process_bytes(image_bytes, mode=dip_mode)
        pm = prep.metadata

        running_bytes = [0]
        enc_enh = (
            self._encode_checked(prep.enhanced_image, output_format, output_quality, running_bytes)
            if include_enhanced_image
            else None
        )
        enc_gray = enc_canny = enc_morph = None
        if include_edge_images:
            enc_gray = self._encode_checked(prep.grayscale_image, output_format, output_quality, running_bytes)
            enc_canny = self._encode_checked(prep.canny_edge_map, "png", 100, running_bytes)
            enc_morph = self._encode_checked(prep.morphological_edge_map, "png", 100, running_bytes)

        hists = (
            {"original": pm.original_histograms, "enhanced": pm.enhanced_histograms}
            if include_histograms
            else None
        )

        return PreprocessAPIResponseSchema(
            request_id=request_id,
            api_version=self.settings.api_version,
            dip_mode=pm.selected_mode.value,
            applied_algorithms=pm.applied_algorithms,
            algorithm_parameters=pm.algorithm_parameters,
            image_information=ImageInformationSchema(
                original_width=pm.original_dimensions.width,
                original_height=pm.original_dimensions.height,
                processed_width=pm.processed_dimensions.width,
                processed_height=pm.processed_dimensions.height,
                exif_orientation=pm.coordinate_transform.exif_orientation,
                annotated_includes_banner=False,
                coordinate_reference="original_normalized_image",
            ),
            original_quality=pm.original_quality,
            enhanced_quality=pm.enhanced_quality,
            histograms=hists,
            timings_ms=pm.algorithm_timings_ms,
            total_processing_time_ms=pm.total_processing_time_ms,
            images=PreprocessImagesSchema(
                enhanced=enc_enh,
                grayscale=enc_gray,
                canny_edges=enc_canny,
                morphological_edges=enc_morph,
            ),
            warnings=pm.warnings,
        )
