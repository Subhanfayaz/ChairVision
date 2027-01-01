"""Environment-backed validated settings for the ChairVision FastAPI backend.

Reuses Phase 1-4 core configuration enums and defaults while resolving all
relative model paths portably against ``BACKEND_DIR``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

from app.core.config import (
    ALLOWED_IMAGE_SIZES,
    BACKEND_DIR,
    DetectionDefaults,
    DetectionProfile,
    DevicePreference,
    ProcessingMode,
)
from app.core.exceptions import ChairVisionError


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _parse_csv(value: str | None, default: Tuple[str, ...]) -> Tuple[str, ...]:
    if value is None or not value.strip():
        return default
    items = tuple(v.strip() for v in value.split(",") if v.strip())
    return items or default


def _resolve_model_path(raw: str | None) -> Path:
    default_rel = "weights/yolo11n.pt"
    candidate = Path(raw.strip()) if raw and raw.strip() else Path(default_rel)
    if candidate.is_absolute():
        return candidate
    return (BACKEND_DIR / candidate).resolve()


@dataclass(frozen=True)
class APISettings:
    """Validated runtime settings for ChairVision API."""

    app_name: str = "ChairVision API"
    app_version: str = "1.0.0"
    api_version: str = "v1"
    app_env: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    model_path: Path = field(default_factory=lambda: _resolve_model_path(None))
    inference_device: DevicePreference = DevicePreference.AUTO
    default_profile: DetectionProfile = DetectionProfile.AUTO
    default_dip_mode: ProcessingMode = ProcessingMode.ADAPTIVE
    default_confidence: float = DetectionDefaults.confidence_default
    default_iou: float = DetectionDefaults.iou_default
    default_imgsz: int = DetectionDefaults.imgsz_default
    default_max_det: int = DetectionDefaults.max_det_default
    tile_size: int = 640
    tile_overlap: float = 0.20

    max_upload_mb: float = 15.0
    max_image_pixels: int = 25_000_000
    multipart_overhead_kb: int = 512

    output_image_format: str = "jpeg"
    output_image_quality: int = 85
    max_output_image_dimension: int = 1600
    max_response_image_mb: float = 8.0

    max_concurrent_inference: int = 1
    max_waiting_requests: int = 2
    rate_limit_per_minute: int = 30
    rate_limit_max_clients: int = 10_000

    cors_allowed_origins: Tuple[str, ...] = (
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    )
    trusted_hosts: Tuple[str, ...] = ("localhost", "127.0.0.1", "testserver")
    trust_proxy_headers: bool = False
    trusted_proxies: Tuple[str, ...] = ()
    enable_startup_warmup: bool = True

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def max_request_body_bytes(self) -> int:
        return self.max_upload_bytes + self.multipart_overhead_kb * 1024

    @property
    def max_response_image_bytes(self) -> int:
        return int(self.max_response_image_mb * 1024 * 1024)

    @property
    def max_megapixels(self) -> float:
        return self.max_image_pixels / 1_000_000.0

    def validate(self) -> None:
        errors: List[str] = []
        if not (1 <= self.port <= 65535):
            errors.append(f"PORT must be in [1, 65535], got {self.port}.")
        if not (0.10 <= self.default_confidence <= 0.90):
            errors.append("DEFAULT_CONFIDENCE must be in [0.10, 0.90].")
        if not (0.10 <= self.default_iou <= 0.90):
            errors.append("DEFAULT_IOU must be in [0.10, 0.90].")
        if self.default_imgsz not in ALLOWED_IMAGE_SIZES:
            errors.append(f"DEFAULT_IMGSZ must be one of {ALLOWED_IMAGE_SIZES}.")
        if self.max_upload_mb <= 0:
            errors.append("MAX_UPLOAD_MB must be > 0.")
        if self.max_image_pixels <= 0:
            errors.append("MAX_IMAGE_PIXELS must be > 0.")
        if self.output_image_format not in ("jpeg", "png"):
            errors.append("OUTPUT_IMAGE_FORMAT must be 'jpeg' or 'png'.")
        if not (1 <= self.output_image_quality <= 100):
            errors.append("OUTPUT_IMAGE_QUALITY must be in [1, 100].")
        if self.max_output_image_dimension < 64:
            errors.append("MAX_OUTPUT_IMAGE_DIMENSION must be >= 64.")
        if self.max_concurrent_inference < 1:
            errors.append("MAX_CONCURRENT_INFERENCE must be >= 1.")
        if self.max_waiting_requests < 0:
            errors.append("MAX_WAITING_REQUESTS must be >= 0.")
        if self.rate_limit_per_minute < 1:
            errors.append("RATE_LIMIT_PER_MINUTE must be >= 1.")
        if "*" in self.cors_allowed_origins and self.app_env.lower() == "production":
            errors.append("Wildcard CORS origin '*' is not permitted in production.")
        if errors:
            raise ChairVisionError(
                "Invalid API configuration: " + "; ".join(errors),
                code="INVALID_CONFIGURATION",
            )


def load_settings() -> APISettings:
    """Load and validate API settings from process environment variables."""
    model_raw = os.getenv("MODEL_PATH") or os.getenv("CHAIRVISION_WEIGHTS_PATH")
    device_raw = (os.getenv("INFERENCE_DEVICE") or os.getenv("CHAIRVISION_DEVICE") or "auto").lower()
    profile_raw = (os.getenv("DEFAULT_PROFILE") or "auto").lower()
    mode_raw = (os.getenv("DEFAULT_DIP_MODE") or os.getenv("CHAIRVISION_MODE") or "adaptive").lower()
    out_fmt = (os.getenv("OUTPUT_IMAGE_FORMAT") or "jpeg").lower()
    if out_fmt == "jpg":
        out_fmt = "jpeg"

    settings = APISettings(
        app_name=os.getenv("APP_NAME", "ChairVision API"),
        app_version=os.getenv("APP_VERSION", "1.0.0"),
        app_env=os.getenv("APP_ENV", "development"),
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        model_path=_resolve_model_path(model_raw),
        inference_device=DevicePreference(device_raw),
        default_profile=DetectionProfile(profile_raw),
        default_dip_mode=ProcessingMode(mode_raw),
        default_confidence=float(os.getenv("DEFAULT_CONFIDENCE", str(DetectionDefaults.confidence_default))),
        default_iou=float(os.getenv("DEFAULT_IOU", str(DetectionDefaults.iou_default))),
        default_imgsz=int(os.getenv("DEFAULT_IMGSZ", str(DetectionDefaults.imgsz_default))),
        default_max_det=int(os.getenv("DEFAULT_MAX_DET", str(DetectionDefaults.max_det_default))),
        tile_size=int(os.getenv("TILE_SIZE", "640")),
        tile_overlap=float(os.getenv("TILE_OVERLAP", "0.20")),
        max_upload_mb=float(os.getenv("MAX_UPLOAD_MB", "15")),
        max_image_pixels=int(os.getenv("MAX_IMAGE_PIXELS", "25000000")),
        multipart_overhead_kb=int(os.getenv("MULTIPART_OVERHEAD_KB", "512")),
        output_image_format=out_fmt,
        output_image_quality=int(os.getenv("OUTPUT_IMAGE_QUALITY", "85")),
        max_output_image_dimension=int(os.getenv("MAX_OUTPUT_IMAGE_DIMENSION", "1600")),
        max_response_image_mb=float(os.getenv("MAX_RESPONSE_IMAGE_MB", "8")),
        max_concurrent_inference=int(os.getenv("MAX_CONCURRENT_INFERENCE", "1")),
        max_waiting_requests=int(os.getenv("MAX_WAITING_REQUESTS", "2")),
        rate_limit_per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE", "30")),
        rate_limit_max_clients=int(os.getenv("RATE_LIMIT_MAX_CLIENTS", "10000")),
        cors_allowed_origins=_parse_csv(
            os.getenv("CORS_ALLOWED_ORIGINS"),
            APISettings.cors_allowed_origins,
        ),
        trusted_hosts=_parse_csv(
            os.getenv("TRUSTED_HOSTS"),
            APISettings.trusted_hosts,
        ),
        trust_proxy_headers=_parse_bool(os.getenv("TRUST_PROXY_HEADERS"), False),
        trusted_proxies=_parse_csv(os.getenv("TRUSTED_PROXIES"), ()),
        enable_startup_warmup=_parse_bool(os.getenv("ENABLE_STARTUP_WARMUP"), True),
    )
    settings.validate()
    return settings
