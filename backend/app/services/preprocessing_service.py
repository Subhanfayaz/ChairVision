"""Unified Digital Image Processing preprocessing service for ChairVision.

Supports four processing modes (ORIGINAL, BALANCED, LOW_LIGHT, ADAPTIVE),
tracks exact coordinate mapping and per-algorithm timings, and produces
auxiliary analysis maps (grayscale, Canny edges, morphological edges) without
altering the 3-channel BGR image contract required for future YOLO11n input.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from app.core.config import PreprocessingConfig, ProcessingMode
from app.core.exceptions import PreprocessingError
from app.schemas.preprocessing import (
    CoordinateTransformSchema,
    HistogramPairSchema,
    HistogramSchema,
    ImageDimensionsSchema,
    ImageQualitySchema,
    PreprocessingMetadata,
    PreprocessingResult,
)
from app.utils.image_edges import (
    apply_canny_edges,
    apply_morphological_edges,
    convert_to_grayscale,
)
from app.utils.image_enhancement import (
    apply_adaptive_gamma,
    apply_clahe_lab,
    apply_unsharp_mask,
)
from app.utils.image_filters import (
    apply_bilateral_filter,
    apply_gaussian_denoise,
    resize_aspect_ratio,
)
from app.utils.image_histogram import (
    HistogramData,
    compute_grayscale_and_luminance_histograms,
)
from app.utils.image_quality import ImageQualityMetrics, analyze_image_quality
from app.utils.image_validator import (
    ValidatedImage,
    validate_and_decode_bytes,
    validate_and_decode_file,
)


def _quality_to_schema(metrics: ImageQualityMetrics) -> ImageQualitySchema:
    return ImageQualitySchema(**asdict(metrics))


def _hist_to_schema(hist: HistogramData) -> HistogramSchema:
    return HistogramSchema(**asdict(hist))


def _hist_pair_to_schema(pair: Dict[str, HistogramData]) -> HistogramPairSchema:
    return HistogramPairSchema(
        grayscale=_hist_to_schema(pair["grayscale"]),
        lab_luminance=_hist_to_schema(pair["lab_luminance"]),
    )


def _timed_step(
    timings: Dict[str, float],
    name: str,
    fn,
    *args,
    **kwargs,
):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    timings[name] = round((time.perf_counter() - t0) * 1000.0, 4)
    return result


class PreprocessingService:
    """Orchestrates validation, quality analysis, enhancement, and edge/histogram analysis."""

    def __init__(self, config: Optional[PreprocessingConfig] = None) -> None:
        self.config = config or PreprocessingConfig()

    def process_file(
        self,
        path: Union[str, Path],
        mode: Optional[ProcessingMode] = None,
    ) -> PreprocessingResult:
        """Validate, decode, and preprocess an image file from disk."""
        selected_mode = self._resolve_mode(mode)
        t_total_start = time.perf_counter()
        timings: Dict[str, float] = {}

        validated = _timed_step(
            timings,
            "validate_and_decode",
            validate_and_decode_file,
            path,
            self.config.validation,
        )
        return self._run_pipeline(validated, selected_mode, timings, t_total_start)

    def process_bytes(
        self,
        data: Union[bytes, bytearray],
        mode: Optional[ProcessingMode] = None,
    ) -> PreprocessingResult:
        """Validate, decode, and preprocess raw uploaded image bytes."""
        selected_mode = self._resolve_mode(mode)
        t_total_start = time.perf_counter()
        timings: Dict[str, float] = {}

        validated = _timed_step(
            timings,
            "validate_and_decode",
            validate_and_decode_bytes,
            data,
            self.config.validation,
        )
        return self._run_pipeline(validated, selected_mode, timings, t_total_start)

    def process_array(
        self,
        image_bgr: np.ndarray,
        mode: Optional[ProcessingMode] = None,
        *,
        image_format: str = "ARRAY",
        source_mode: str = "BGR",
    ) -> PreprocessingResult:
        """Preprocess an already-decoded 3-channel BGR uint8 NumPy array."""
        if (
            image_bgr is None
            or not isinstance(image_bgr, np.ndarray)
            or image_bgr.size == 0
            or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3
        ):
            raise PreprocessingError(
                "process_array expects a non-empty 3-channel BGR numpy array."
            )

        selected_mode = self._resolve_mode(mode)
        t_total_start = time.perf_counter()
        arr = np.ascontiguousarray(image_bgr, dtype=np.uint8)
        h, w = arr.shape[:2]
        validated = ValidatedImage(
            image_bgr=arr,
            image_format=image_format,
            source_mode=source_mode,
            file_size_bytes=int(arr.nbytes),
            width=w,
            height=h,
            exif_orientation=1,
            exif_transposed=False,
            warnings=[],
        )
        return self._run_pipeline(validated, selected_mode, {}, t_total_start)

    def _resolve_mode(self, mode: Optional[ProcessingMode]) -> ProcessingMode:
        if mode is None:
            return self.config.default_mode
        if isinstance(mode, ProcessingMode):
            return mode
        try:
            return ProcessingMode(str(mode).lower())
        except ValueError as exc:
            valid = ", ".join(m.value for m in ProcessingMode)
            raise PreprocessingError(
                f"Unsupported processing mode '{mode}'. Valid modes: {valid}."
            ) from exc

    def _run_pipeline(
        self,
        validated: ValidatedImage,
        mode: ProcessingMode,
        timings: Dict[str, float],
        t_total_start: float,
    ) -> PreprocessingResult:
        alg = self.config.algorithms
        warnings: List[str] = list(validated.warnings)
        applied_algorithms: List[str] = []
        algorithm_params: Dict[str, Any] = {}

        original_bgr = validated.image_bgr
        orig_w, orig_h = validated.width, validated.height

        # 1. Analyze original image quality (before resize/enhancement).
        original_quality = _timed_step(
            timings,
            "quality_analysis_original",
            analyze_image_quality,
            original_bgr,
            self.config.quality,
        )

        # 2. Original histograms.
        orig_histograms = _timed_step(
            timings,
            "histograms_original",
            compute_grayscale_and_luminance_histograms,
            original_bgr,
            alg.histogram_bins,
        )

        # 3. Aspect-ratio-preserving resize (skipped in ORIGINAL mode).
        working_bgr = original_bgr.copy()
        resized_flag = False
        scale_x, scale_y = 1.0, 1.0
        proc_w, proc_h = orig_w, orig_h

        if mode != ProcessingMode.ORIGINAL and self.config.enable_resize:
            resize_res = _timed_step(
                timings,
                "resize_aspect_ratio",
                resize_aspect_ratio,
                working_bgr,
                alg.max_dimension,
            )
            working_bgr = resize_res.image
            proc_w, proc_h = resize_res.processed_width, resize_res.processed_height
            scale_x, scale_y = resize_res.scale_x, resize_res.scale_y
            resized_flag = resize_res.resized
            if resized_flag:
                applied_algorithms.append("resize_aspect_ratio")
                algorithm_params["resize_aspect_ratio"] = {
                    "max_dimension": alg.max_dimension,
                    "from": [orig_w, orig_h],
                    "to": [proc_w, proc_h],
                    "scale_x": round(scale_x, 6),
                    "scale_y": round(scale_y, 6),
                }

        # Analyze working quality if resized so adaptive decisions match working pixels.
        working_quality = (
            analyze_image_quality(working_bgr, self.config.quality)
            if resized_flag
            else original_quality
        )

        # 4. Mode-specific enhancement pipeline (always keeps 3-channel BGR).
        enhanced_bgr = self._apply_mode(
            working_bgr=working_bgr,
            quality=working_quality,
            mode=mode,
            applied_algorithms=applied_algorithms,
            algorithm_params=algorithm_params,
            timings=timings,
            warnings=warnings,
        )

        # 5. Enhanced quality metrics & histograms.
        enhanced_quality = _timed_step(
            timings,
            "quality_analysis_enhanced",
            analyze_image_quality,
            enhanced_bgr,
            self.config.quality,
        )
        enhanced_histograms = _timed_step(
            timings,
            "histograms_enhanced",
            compute_grayscale_and_luminance_histograms,
            enhanced_bgr,
            alg.histogram_bins,
        )

        # 6. Auxiliary analysis maps (NOT primary YOLO input).
        grayscale = _timed_step(
            timings,
            "grayscale_conversion",
            convert_to_grayscale,
            enhanced_bgr,
        )
        canny_res = _timed_step(
            timings,
            "canny_edge_detection",
            apply_canny_edges,
            grayscale,
            sigma=alg.canny_sigma,
            min_lower=alg.canny_min_lower,
            max_upper=alg.canny_max_upper,
            blur_kernel_size=alg.canny_blur_kernel_size,
        )
        algorithm_params["canny_edge_detection"] = {
            "sigma": alg.canny_sigma,
            "lower_threshold": canny_res.lower_threshold,
            "upper_threshold": canny_res.upper_threshold,
            "median_intensity": canny_res.median_intensity,
            "blur_kernel_size": alg.canny_blur_kernel_size,
        }

        morph_edges = _timed_step(
            timings,
            "morphological_edge_analysis",
            apply_morphological_edges,
            canny_res.edge_map,
            kernel_size=alg.morph_kernel_size,
            open_iterations=alg.morph_open_iterations,
            close_iterations=alg.morph_close_iterations,
        )
        algorithm_params["morphological_edge_analysis"] = {
            "kernel_size": alg.morph_kernel_size,
            "open_iterations": alg.morph_open_iterations,
            "close_iterations": alg.morph_close_iterations,
        }

        if not applied_algorithms:
            applied_algorithms.append("none")

        coord_transform = CoordinateTransformSchema(
            original_width=orig_w,
            original_height=orig_h,
            processed_width=proc_w,
            processed_height=proc_h,
            scale_x=round(scale_x, 8),
            scale_y=round(scale_y, 8),
            inverse_scale_x=round(orig_w / float(proc_w), 8),
            inverse_scale_y=round(orig_h / float(proc_h), 8),
            exif_orientation=validated.exif_orientation,
            exif_transposed=validated.exif_transposed,
            resized=resized_flag,
        )

        total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 4)

        metadata = PreprocessingMetadata(
            image_format=validated.image_format,
            source_mode=validated.source_mode,
            file_size_bytes=validated.file_size_bytes,
            selected_mode=mode,
            applied_algorithms=applied_algorithms,
            algorithm_parameters=algorithm_params,
            original_dimensions=ImageDimensionsSchema(width=orig_w, height=orig_h),
            processed_dimensions=ImageDimensionsSchema(width=proc_w, height=proc_h),
            coordinate_transform=coord_transform,
            original_quality=_quality_to_schema(original_quality),
            enhanced_quality=_quality_to_schema(enhanced_quality),
            original_histograms=_hist_pair_to_schema(orig_histograms),
            enhanced_histograms=_hist_pair_to_schema(enhanced_histograms),
            algorithm_timings_ms=timings,
            total_processing_time_ms=total_ms,
            warnings=warnings,
        )

        return PreprocessingResult(
            original_image=original_bgr,
            enhanced_image=enhanced_bgr,
            grayscale_image=grayscale,
            canny_edge_map=canny_res.edge_map,
            morphological_edge_map=morph_edges,
            metadata=metadata,
        )

    def _apply_mode(
        self,
        working_bgr: np.ndarray,
        quality: ImageQualityMetrics,
        mode: ProcessingMode,
        applied_algorithms: List[str],
        algorithm_params: Dict[str, Any],
        timings: Dict[str, float],
        warnings: List[str],
    ) -> np.ndarray:
        alg = self.config.algorithms
        qt = self.config.quality
        img = working_bgr.copy()

        if mode == ProcessingMode.ORIGINAL:
            return img

        if mode == ProcessingMode.BALANCED:
            # Mild denoising only when elevated noise is detected.
            if quality.impulse_noise_ratio >= qt.impulse_noise_ratio_threshold:
                img = _timed_step(
                    timings,
                    "gaussian_denoise",
                    apply_gaussian_denoise,
                    img,
                    kernel_size=alg.gaussian_kernel_size,
                    sigma=alg.gaussian_sigma,
                )
                applied_algorithms.append("gaussian_denoise")
                algorithm_params["gaussian_denoise"] = {
                    "kernel_size": alg.gaussian_kernel_size,
                    "sigma": alg.gaussian_sigma,
                }
            elif quality.noise_class != "low":
                img = _timed_step(
                    timings,
                    "bilateral_filter",
                    apply_bilateral_filter,
                    img,
                    diameter=alg.bilateral_diameter,
                    sigma_color=alg.bilateral_sigma_color,
                    sigma_space=alg.bilateral_sigma_space,
                )
                applied_algorithms.append("bilateral_filter")
                algorithm_params["bilateral_filter"] = {
                    "diameter": alg.bilateral_diameter,
                    "sigma_color": alg.bilateral_sigma_color,
                    "sigma_space": alg.bilateral_sigma_space,
                }

            # Conservative CLAHE on LAB L-channel.
            img = _timed_step(
                timings,
                "clahe_lab",
                apply_clahe_lab,
                img,
                clip_limit=alg.clahe_clip_limit_balanced,
                tile_grid_size=alg.clahe_tile_grid_size,
            )
            applied_algorithms.append("clahe_lab")
            algorithm_params["clahe_lab"] = {
                "clip_limit": alg.clahe_clip_limit_balanced,
                "tile_grid_size": list(alg.clahe_tile_grid_size),
            }

            # Optional conservative sharpening when not noisy or already sharp.
            if (
                quality.sharpness_class in ("very_blurry", "blurry")
                and quality.noise_class != "high"
            ):
                img = _timed_step(
                    timings,
                    "unsharp_mask",
                    apply_unsharp_mask,
                    img,
                    kernel_size=alg.unsharp_kernel_size,
                    sigma=alg.unsharp_sigma,
                    amount=alg.unsharp_amount_balanced,
                    threshold=alg.unsharp_threshold,
                )
                applied_algorithms.append("unsharp_mask")
                algorithm_params["unsharp_mask"] = {
                    "kernel_size": alg.unsharp_kernel_size,
                    "sigma": alg.unsharp_sigma,
                    "amount": alg.unsharp_amount_balanced,
                    "threshold": alg.unsharp_threshold,
                }
            return img

        if mode == ProcessingMode.LOW_LIGHT:
            # 1. Adaptive brightness correction (brighten dark images safely).
            gamma_res = _timed_step(
                timings,
                "adaptive_gamma",
                apply_adaptive_gamma,
                img,
                target_luminance=alg.gamma_target_luminance,
                gamma_min=alg.gamma_low_light_min,
                gamma_max=alg.gamma_low_light_max,
                skip_tolerance=alg.gamma_skip_tolerance,
            )
            img = gamma_res.image
            if not gamma_res.skipped:
                applied_algorithms.append("adaptive_gamma")
                algorithm_params["adaptive_gamma"] = {
                    "gamma": round(gamma_res.gamma, 4),
                    "target_luminance": alg.gamma_target_luminance,
                    "mean_luminance_before": round(gamma_res.mean_luminance_before, 4),
                }
            else:
                warnings.append(f"adaptive_gamma skipped: {gamma_res.reason}")

            # 2. Noise-aware bilateral filtering (brightening can amplify sensor noise).
            post_gamma_quality = analyze_image_quality(img, qt)
            if (
                quality.noise_class != "low"
                or post_gamma_quality.noise_class != "low"
            ):
                img = _timed_step(
                    timings,
                    "bilateral_filter",
                    apply_bilateral_filter,
                    img,
                    diameter=alg.bilateral_low_light_diameter,
                    sigma_color=alg.bilateral_low_light_sigma_color,
                    sigma_space=alg.bilateral_low_light_sigma_space,
                )
                applied_algorithms.append("bilateral_filter")
                algorithm_params["bilateral_filter"] = {
                    "diameter": alg.bilateral_low_light_diameter,
                    "sigma_color": alg.bilateral_low_light_sigma_color,
                    "sigma_space": alg.bilateral_low_light_sigma_space,
                }

            # 3. CLAHE on LAB L-channel for local shadow contrast.
            img = _timed_step(
                timings,
                "clahe_lab",
                apply_clahe_lab,
                img,
                clip_limit=alg.clahe_clip_limit_low_light,
                tile_grid_size=alg.clahe_tile_grid_size,
            )
            applied_algorithms.append("clahe_lab")
            algorithm_params["clahe_lab"] = {
                "clip_limit": alg.clahe_clip_limit_low_light,
                "tile_grid_size": list(alg.clahe_tile_grid_size),
            }
            return img

        # --- ProcessingMode.ADAPTIVE ---
        denoised = False

        # Step A: Noise reduction only if detected.
        if quality.impulse_noise_ratio >= qt.impulse_noise_ratio_threshold:
            img = _timed_step(
                timings,
                "gaussian_denoise",
                apply_gaussian_denoise,
                img,
                kernel_size=alg.gaussian_kernel_size,
                sigma=alg.gaussian_sigma,
            )
            applied_algorithms.append("gaussian_denoise")
            algorithm_params["gaussian_denoise"] = {
                "kernel_size": alg.gaussian_kernel_size,
                "sigma": alg.gaussian_sigma,
                "trigger": "impulse_noise",
            }
            denoised = True
        elif quality.noise_class in ("moderate", "high"):
            use_stronger = quality.noise_class == "high"
            d = alg.bilateral_low_light_diameter if use_stronger else alg.bilateral_diameter
            sc = (
                alg.bilateral_low_light_sigma_color
                if use_stronger
                else alg.bilateral_sigma_color
            )
            ss = (
                alg.bilateral_low_light_sigma_space
                if use_stronger
                else alg.bilateral_sigma_space
            )
            img = _timed_step(
                timings,
                "bilateral_filter",
                apply_bilateral_filter,
                img,
                diameter=d,
                sigma_color=sc,
                sigma_space=ss,
            )
            applied_algorithms.append("bilateral_filter")
            algorithm_params["bilateral_filter"] = {
                "diameter": d,
                "sigma_color": sc,
                "sigma_space": ss,
                "trigger": f"noise_{quality.noise_class}",
            }
            denoised = True

        # Step B: Brightness correction only for dark/very_dark/underexposed or very_bright/overexposed.
        needs_brightness = (
            quality.brightness_class in ("very_dark", "dark", "very_bright")
            or quality.exposure_class in ("underexposed", "overexposed")
        )
        if needs_brightness:
            gamma_res = _timed_step(
                timings,
                "adaptive_gamma",
                apply_adaptive_gamma,
                img,
                target_luminance=alg.gamma_target_luminance,
                gamma_min=alg.gamma_min,
                gamma_max=alg.gamma_max,
                skip_tolerance=alg.gamma_skip_tolerance,
            )
            img = gamma_res.image
            if not gamma_res.skipped:
                applied_algorithms.append("adaptive_gamma")
                algorithm_params["adaptive_gamma"] = {
                    "gamma": round(gamma_res.gamma, 4),
                    "target_luminance": alg.gamma_target_luminance,
                    "mean_luminance_before": round(gamma_res.mean_luminance_before, 4),
                }
            else:
                warnings.append(f"adaptive_gamma skipped: {gamma_res.reason}")

        # Step C: CLAHE only when contrast is low or image is dark.
        if quality.contrast_class == "low":
            clip = alg.clahe_clip_limit_adaptive_strong
            img = _timed_step(
                timings,
                "clahe_lab",
                apply_clahe_lab,
                img,
                clip_limit=clip,
                tile_grid_size=alg.clahe_tile_grid_size,
            )
            applied_algorithms.append("clahe_lab")
            algorithm_params["clahe_lab"] = {
                "clip_limit": clip,
                "tile_grid_size": list(alg.clahe_tile_grid_size),
                "trigger": "low_contrast",
            }
        elif quality.brightness_class in ("very_dark", "dark"):
            clip = alg.clahe_clip_limit_adaptive_mild
            img = _timed_step(
                timings,
                "clahe_lab",
                apply_clahe_lab,
                img,
                clip_limit=clip,
                tile_grid_size=alg.clahe_tile_grid_size,
            )
            applied_algorithms.append("clahe_lab")
            algorithm_params["clahe_lab"] = {
                "clip_limit": clip,
                "tile_grid_size": list(alg.clahe_tile_grid_size),
                "trigger": f"brightness_{quality.brightness_class}",
            }

        # Step D: Conservative sharpening only when blurry and noise is not high.
        if quality.sharpness_class in ("very_blurry", "blurry"):
            if quality.noise_class == "high" and not denoised:
                warnings.append(
                    "Skipped unsharp masking because image noise is high."
                )
            elif quality.noise_class == "high":
                warnings.append(
                    "Skipped unsharp masking to avoid amplifying residual high noise."
                )
            else:
                img = _timed_step(
                    timings,
                    "unsharp_mask",
                    apply_unsharp_mask,
                    img,
                    kernel_size=alg.unsharp_kernel_size,
                    sigma=alg.unsharp_sigma,
                    amount=alg.unsharp_amount_adaptive,
                    threshold=alg.unsharp_threshold,
                )
                applied_algorithms.append("unsharp_mask")
                algorithm_params["unsharp_mask"] = {
                    "kernel_size": alg.unsharp_kernel_size,
                    "sigma": alg.unsharp_sigma,
                    "amount": alg.unsharp_amount_adaptive,
                    "threshold": alg.unsharp_threshold,
                }

        return img
