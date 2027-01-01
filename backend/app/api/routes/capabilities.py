"""Backend capabilities discovery endpoint for Flutter integration."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.core.config import (
    ALLOWED_IMAGE_SIZES,
    DetectionDefaults,
    DetectionProfile,
    ProcessingMode,
)
from app.schemas.capabilities import CapabilitiesResponseSchema, NumericRangeSchema

router = APIRouter(prefix="/api/v1", tags=["Capabilities"])


@router.get(
    "/capabilities",
    response_model=CapabilitiesResponseSchema,
    summary="Discover backend capabilities, limits, and supported options",
)
async def get_capabilities(request: Request) -> CapabilitiesResponseSchema:
    state = request.app.state.runtime
    cfg = state.settings
    ms = state.model_service
    resolved_dev, _ = ms.resolve_device(cfg.inference_device)
    return CapabilitiesResponseSchema(
        app_name=cfg.app_name,
        api_version=cfg.api_version,
        model_name="YOLO11n",
        chair_class_id=DetectionDefaults.coco_chair_class_id,
        supported_profiles=[p.value for p in DetectionProfile],
        profile_descriptions={
            "fast": "Quick global detection at 640 resolution for simple scenes.",
            "balanced": "Balanced speed and detail using global 960 resolution.",
            "high_accuracy": "More detailed fused global+tiled detection for dense classrooms (does not guarantee higher accuracy on every scene).",
            "auto": "Automatically selects a suitable strategy using bounded escalation.",
        },
        default_profile=cfg.default_profile.value,
        supported_dip_modes=[m.value for m in ProcessingMode],
        default_dip_mode=cfg.default_dip_mode.value,
        supported_image_formats=["JPEG", "PNG", "WEBP"],
        max_upload_bytes=cfg.max_upload_bytes,
        max_upload_mb=cfg.max_upload_mb,
        max_image_pixels=cfg.max_image_pixels,
        confidence_range=NumericRangeSchema(
            min=DetectionDefaults.confidence_min,
            max=DetectionDefaults.confidence_max,
            default=cfg.default_confidence,
        ),
        iou_range=NumericRangeSchema(
            min=DetectionDefaults.iou_min,
            max=DetectionDefaults.iou_max,
            default=cfg.default_iou,
        ),
        supported_inference_resolutions=list(ALLOWED_IMAGE_SIZES),
        default_inference_resolution=cfg.default_imgsz,
        supported_output_formats=["jpeg", "png"],
        default_output_format=cfg.output_image_format,
        default_output_quality=cfg.output_image_quality,
        comparison_available=True,
        tiled_inference_available=True,
        actual_device=ms.active_device or resolved_dev,
        limitations=[
            "Detects COCO class 56 ('chair') only; does not classify chair material/subtype.",
            "Completely occluded chairs cannot be counted from a single 2D photograph.",
            "Image enhancement does not guarantee higher detection accuracy.",
            "HEIC/HEIF and MPO iPhone containers must be converted to JPEG prior to upload.",
            "Ground-truth calibration on real campus photos is still preliminary.",
        ],
    )
