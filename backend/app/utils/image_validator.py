"""Safe image validation, decoding, EXIF orientation, and channel normalization.

Supports JPEG, PNG, and WEBP with pre-decode file-size and pixel-count guards
to reject oversized images and decompression bombs before allocating full
pixel buffers.
"""

from __future__ import annotations

import io
import warnings as py_warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError

from app.core.config import ValidationConfig
from app.core.exceptions import (
    CorruptedImageError,
    EmptyImageError,
    ImageDimensionsError,
    ImageTooLargeError,
    UnsupportedImageFormatError,
)

# Strictly reject truncated images during decoding.
ImageFile.LOAD_TRUNCATED_IMAGES = False

_EXIF_ORIENTATION_TAG = 274


@dataclass(frozen=True)
class ValidatedImage:
    """Result of validating, orienting, and normalizing an input image."""

    image_bgr: np.ndarray
    image_format: str
    source_mode: str
    file_size_bytes: int
    width: int
    height: int
    exif_orientation: int = 1
    exif_transposed: bool = False
    warnings: List[str] = field(default_factory=list)


def _extract_exif_orientation(img: Image.Image) -> int:
    """Read EXIF orientation tag safely, defaulting to 1 (normal)."""
    try:
        exif = img.getexif()
        if exif:
            value = exif.get(_EXIF_ORIENTATION_TAG, 1)
            if isinstance(value, int) and 1 <= value <= 8:
                return value
    except Exception:
        return 1
    return 1


def _composite_rgba_to_rgb(
    rgba_img: Image.Image,
    background_rgb: Tuple[int, int, int],
) -> np.ndarray:
    """Alpha-composite an RGBA Pillow image onto a solid RGB background."""
    rgba = np.asarray(rgba_img, dtype=np.float32)
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3:4] / 255.0
    bg = np.array(background_rgb, dtype=np.float32).reshape(1, 1, 3)
    composited = rgb * alpha + bg * (1.0 - alpha)
    return np.clip(np.rint(composited), 0, 255).astype(np.uint8)


def _normalize_to_bgr(
    img: Image.Image,
    background_rgb: Tuple[int, int, int],
    norm_warnings: List[str],
) -> Tuple[np.ndarray, str]:
    """Convert any decoded Pillow image mode into a contiguous 3-ch BGR uint8 array."""
    source_mode = img.mode

    if source_mode == "RGBA":
        rgb = _composite_rgba_to_rgb(img, background_rgb)
        norm_warnings.append(
            f"Converted RGBA image to BGR using background RGB {background_rgb}."
        )
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), source_mode

    if source_mode == "LA":
        rgba = img.convert("RGBA")
        rgb = _composite_rgba_to_rgb(rgba, background_rgb)
        norm_warnings.append(
            f"Converted LA image to BGR using background RGB {background_rgb}."
        )
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), source_mode

    if source_mode == "PA" or (source_mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        rgb = _composite_rgba_to_rgb(rgba, background_rgb)
        norm_warnings.append(
            f"Converted palette image with transparency ({source_mode}) to BGR "
            f"using background RGB {background_rgb}."
        )
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), source_mode

    if source_mode in ("L", "1"):
        gray = np.asarray(img.convert("L"), dtype=np.uint8)
        norm_warnings.append(f"Converted grayscale ({source_mode}) image to 3-channel BGR.")
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), source_mode

    if source_mode in ("I", "I;16", "F"):
        arr = np.asarray(img, dtype=np.float32)
        min_val, max_val = float(np.min(arr)), float(np.max(arr))
        if max_val > min_val:
            scaled = (arr - min_val) / (max_val - min_val) * 255.0
        else:
            scaled = np.zeros_like(arr)
        gray = np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
        norm_warnings.append(
            f"Normalized high-bit/float grayscale ({source_mode}) image to 8-bit BGR."
        )
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), source_mode

    if source_mode == "RGB":
        rgb = np.asarray(img, dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), source_mode

    # Fallback for CMYK, YCbCr, palette without alpha, etc.
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    norm_warnings.append(f"Converted image mode '{source_mode}' to RGB/BGR.")
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), source_mode


def validate_and_decode_bytes(
    data: Union[bytes, bytearray],
    config: Optional[ValidationConfig] = None,
) -> ValidatedImage:
    """Validate and safely decode raw image bytes into a normalized BGR array.

    Performs pre-decode checks on byte size, container format, and header
    dimensions before decoding pixel data into memory.
    """
    cfg = config or ValidationConfig()

    if data is None or len(data) == 0:
        raise EmptyImageError()

    file_size = len(data)
    if file_size > cfg.max_file_size_bytes:
        max_mb = cfg.max_file_size_bytes / (1024 * 1024)
        actual_mb = file_size / (1024 * 1024)
        raise ImageTooLargeError(
            f"Image size {actual_mb:.2f} MB exceeds maximum allowed {max_mb:.2f} MB."
        )

    max_pixels = int(cfg.max_megapixels * 1_000_000)
    norm_warnings: List[str] = []

    try:
        with py_warnings.catch_warnings():
            py_warnings.simplefilter("error", Image.DecompressionBombWarning)
            previous_max = Image.MAX_IMAGE_PIXELS
            Image.MAX_IMAGE_PIXELS = max_pixels
            try:
                def _safe_pil_open(fp: io.BytesIO) -> Image.Image:
                    # Ultralytics 8.4.x monkey-patches PIL.Image.open to auto-pip-install
                    # `pi-heif` on UnidentifiedImageError. Prefer the unpatched opener
                    # if present so invalid payloads fail fast offline without installs.
                    opener = Image.open
                    try:
                        import sys as _sys

                        patches_mod = _sys.modules.get("ultralytics.utils.patches")
                        unpatched = getattr(patches_mod, "_image_open", None) if patches_mod else None
                        if callable(unpatched):
                            opener = unpatched
                    except Exception:
                        pass
                    return opener(fp)

                with _safe_pil_open(io.BytesIO(data)) as img:
                    # --- Pre-decode header checks ---
                    image_format = (img.format or "").upper()
                    if image_format not in cfg.allowed_formats:
                        raise UnsupportedImageFormatError(
                            f"Unsupported image format '{image_format or 'UNKNOWN'}'. "
                            f"Allowed formats: {', '.join(cfg.allowed_formats)}."
                        )

                    raw_w, raw_h = img.size
                    if raw_w < cfg.min_dimension or raw_h < cfg.min_dimension:
                        raise ImageDimensionsError(
                            f"Image dimensions ({raw_w}x{raw_h}) are below minimum "
                            f"{cfg.min_dimension}x{cfg.min_dimension}."
                        )

                    total_pixels = raw_w * raw_h
                    if total_pixels > max_pixels:
                        actual_mp = total_pixels / 1_000_000.0
                        raise ImageDimensionsError(
                            f"Image resolution {raw_w}x{raw_h} ({actual_mp:.2f} MP) exceeds "
                            f"maximum allowed {cfg.max_megapixels:.2f} MP."
                        )

                    # Read EXIF orientation before full pixel decode / transpose.
                    exif_orientation = _extract_exif_orientation(img)

                    # Decode full pixel buffer strictly (fails on truncation/corruption).
                    img.load()

                    # Apply EXIF orientation correction if present.
                    exif_transposed = False
                    if exif_orientation != 1:
                        try:
                            img = ImageOps.exif_transpose(img)
                            exif_transposed = True
                        except Exception as exc:
                            norm_warnings.append(
                                f"EXIF orientation correction failed ({exc}); "
                                "proceeding with raw orientation."
                            )

                    # Re-check post-transpose dimensions (defensive).
                    final_w, final_h = img.size
                    if final_w * final_h > max_pixels:
                        raise ImageDimensionsError(
                            f"Decoded image resolution {final_w}x{final_h} exceeds "
                            f"maximum allowed {cfg.max_megapixels:.2f} MP."
                        )

                    bgr, source_mode = _normalize_to_bgr(
                        img, cfg.alpha_background_rgb, norm_warnings
                    )
            finally:
                Image.MAX_IMAGE_PIXELS = previous_max
    except (
        EmptyImageError,
        UnsupportedImageFormatError,
        ImageTooLargeError,
        ImageDimensionsError,
        CorruptedImageError,
    ):
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageDimensionsError(
            f"Image rejected as potential decompression bomb: {exc}"
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise CorruptedImageError(
            f"Failed to decode image payload: {exc}"
        ) from exc

    bgr = np.ascontiguousarray(bgr, dtype=np.uint8)
    height, width = bgr.shape[:2]

    if bgr.size == 0 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise CorruptedImageError("Decoded image array is empty or has invalid shape.")

    return ValidatedImage(
        image_bgr=bgr,
        image_format=image_format,
        source_mode=source_mode,
        file_size_bytes=file_size,
        width=width,
        height=height,
        exif_orientation=exif_orientation,
        exif_transposed=exif_transposed,
        warnings=norm_warnings,
    )


def validate_and_decode_file(
    path: Union[str, Path],
    config: Optional[ValidationConfig] = None,
) -> ValidatedImage:
    """Validate and safely decode an image file from disk."""
    cfg = config or ValidationConfig()
    file_path = Path(path)

    if not file_path.exists():
        raise CorruptedImageError(f"Image file not found: {file_path}")
    if not file_path.is_file():
        raise CorruptedImageError(f"Path is not a file: {file_path}")

    # Check file size on disk before reading bytes into memory.
    try:
        file_size = file_path.stat().st_size
    except OSError as exc:
        raise CorruptedImageError(f"Unable to stat image file: {exc}") from exc

    if file_size == 0:
        raise EmptyImageError(f"Image file is empty: {file_path}")

    if file_size > cfg.max_file_size_bytes:
        max_mb = cfg.max_file_size_bytes / (1024 * 1024)
        actual_mb = file_size / (1024 * 1024)
        raise ImageTooLargeError(
            f"Image file '{file_path.name}' is {actual_mb:.2f} MB, exceeding "
            f"maximum allowed {max_mb:.2f} MB."
        )

    try:
        raw_bytes = file_path.read_bytes()
    except OSError as exc:
        raise CorruptedImageError(f"Unable to read image file: {exc}") from exc

    return validate_and_decode_bytes(raw_bytes, config=cfg)
