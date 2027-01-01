"""Tests for safe image validation, EXIF orientation, and channel normalization."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.core.config import ValidationConfig
from app.core.exceptions import (
    CorruptedImageError,
    EmptyImageError,
    ImageDimensionsError,
    ImageTooLargeError,
    UnsupportedImageFormatError,
)
from app.utils.image_validator import (
    validate_and_decode_bytes,
    validate_and_decode_file,
)


def _encode_image(img: Image.Image, fmt: str, **save_kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_valid_formats_decode_to_bgr_uint8(fmt: str) -> None:
    arr = np.full((60, 80, 3), (20, 120, 220), dtype=np.uint8)
    raw = _encode_image(Image.fromarray(arr, mode="RGB"), fmt)

    result = validate_and_decode_bytes(raw)
    assert result.image_format == fmt
    assert result.width == 80
    assert result.height == 60
    assert result.image_bgr.shape == (60, 80, 3)
    assert result.image_bgr.dtype == np.uint8
    assert result.image_bgr.flags["C_CONTIGUOUS"]
    # Verify RGB (20, 120, 220) -> BGR (220, 120, 20) channel ordering (tolerance for lossy codecs)
    mean_b, mean_g, mean_r = result.image_bgr.mean(axis=(0, 1))
    assert mean_b > mean_g > mean_r


def test_empty_bytes_rejected() -> None:
    with pytest.raises(EmptyImageError):
        validate_and_decode_bytes(b"")


def test_corrupted_bytes_rejected() -> None:
    with pytest.raises(CorruptedImageError):
        validate_and_decode_bytes(b"\xff\xd8\xff\xe0NOT_A_REAL_JPEG_DATA")


def test_truncated_jpeg_rejected() -> None:
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    valid_jpeg = _encode_image(Image.fromarray(arr), "JPEG")
    truncated = valid_jpeg[: len(valid_jpeg) // 3]
    with pytest.raises(CorruptedImageError):
        validate_and_decode_bytes(truncated)


def test_unsupported_format_rejected() -> None:
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    bmp_bytes = _encode_image(Image.fromarray(arr), "BMP")
    with pytest.raises(UnsupportedImageFormatError):
        validate_and_decode_bytes(bmp_bytes)


def test_oversized_file_bytes_rejected_before_decode() -> None:
    # Raw payload exceeding 15 MB default limit (no real image decoding needed).
    oversized = b"\x00" * (15 * 1024 * 1024 + 1)
    with pytest.raises(ImageTooLargeError):
        validate_and_decode_bytes(oversized)


def test_oversized_file_on_disk_rejected(tmp_path: Path) -> None:
    big_file = tmp_path / "too_big.jpg"
    big_file.write_bytes(b"x" * 2048)
    cfg = ValidationConfig(max_file_size_bytes=1024)
    with pytest.raises(ImageTooLargeError):
        validate_and_decode_file(big_file, config=cfg)


def test_oversized_megapixels_rejected_before_full_decode() -> None:
    # Small compressed PNG with 1000x1000 = 1.0 MP rejected under 0.5 MP cap.
    arr = np.zeros((1000, 1000, 3), dtype=np.uint8)
    png_bytes = _encode_image(Image.fromarray(arr), "PNG")
    cfg = ValidationConfig(max_megapixels=0.5)
    with pytest.raises(ImageDimensionsError):
        validate_and_decode_bytes(png_bytes, config=cfg)


def test_default_25mp_limit_rejects_huge_png_header() -> None:
    # Solid 5500x5000 = 27.5 MP PNG compresses to a tiny file (<100 KB),
    # exercising pre-decode rejection against the real 25 MP limit.
    big_img = Image.new("RGB", (5500, 5000), color=(0, 0, 0))
    png_bytes = _encode_image(big_img, "PNG")
    assert len(png_bytes) < 1024 * 1024
    with pytest.raises(ImageDimensionsError):
        validate_and_decode_bytes(png_bytes)


def test_exif_orientation_6_transposes_dimensions() -> None:
    # Landscape 120x60 tagged with EXIF Orientation=6 (Rotate 90 CW) -> 60x120.
    img = Image.new("RGB", (120, 60), color=(100, 150, 200))
    exif = Image.Exif()
    exif[274] = 6  # Orientation tag: Rotate 90 CW
    raw = _encode_image(img, "JPEG", exif=exif.tobytes())

    result = validate_and_decode_bytes(raw)
    assert result.exif_orientation == 6
    assert result.exif_transposed is True
    assert result.width == 60
    assert result.height == 120
    assert result.image_bgr.shape == (120, 60, 3)


def test_grayscale_l_normalized_to_3_channel_bgr() -> None:
    gray = np.full((40, 50), 137, dtype=np.uint8)
    raw = _encode_image(Image.fromarray(gray, mode="L"), "PNG")

    result = validate_and_decode_bytes(raw)
    assert result.source_mode == "L"
    assert result.image_bgr.shape == (40, 50, 3)
    assert result.image_bgr.dtype == np.uint8
    assert np.all(result.image_bgr == 137)
    assert any("grayscale" in w.lower() for w in result.warnings)


def test_rgba_alpha_composited_onto_background() -> None:
    rgba = np.zeros((40, 40, 4), dtype=np.uint8)
    # Left half fully transparent, right half opaque red (RGB=255,0,0)
    rgba[:, 20:, 0] = 255
    rgba[:, 20:, 3] = 255
    raw = _encode_image(Image.fromarray(rgba, mode="RGBA"), "PNG")

    cfg = ValidationConfig(alpha_background_rgb=(255, 255, 255))
    result = validate_and_decode_bytes(raw, config=cfg)
    assert result.source_mode == "RGBA"
    assert result.image_bgr.shape == (40, 40, 3)
    # Left half composited onto white background
    assert np.all(result.image_bgr[:, :20] == (255, 255, 255))
    # Right half opaque red -> BGR (0, 0, 255)
    assert np.all(result.image_bgr[:, 20:] == (0, 0, 255))


def test_la_and_palette_transparency_normalized() -> None:
    la = np.zeros((20, 20, 2), dtype=np.uint8)
    la[:, :, 0] = 50
    la[:, :, 1] = 0  # fully transparent -> becomes white background
    raw_la = _encode_image(Image.fromarray(la, mode="LA"), "PNG")
    res_la = validate_and_decode_bytes(raw_la)
    assert res_la.image_bgr.shape == (20, 20, 3)
    assert np.all(res_la.image_bgr == 255)

    p_img = Image.new("RGBA", (20, 20), (0, 0, 0, 0)).convert("P")
    p_img.info["transparency"] = 0
    raw_p = _encode_image(p_img, "PNG", transparency=0)
    res_p = validate_and_decode_bytes(raw_p)
    assert res_p.image_bgr.shape == (20, 20, 3)


def test_missing_or_empty_file_rejected(tmp_path: Path) -> None:
    with pytest.raises(CorruptedImageError):
        validate_and_decode_file(tmp_path / "does_not_exist.jpg")

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(EmptyImageError):
        validate_and_decode_file(empty_file)
