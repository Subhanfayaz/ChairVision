"""Generate controlled synthetic test images for ChairVision Phase 2 verification.

IMPORTANT: These images are strictly synthetic geometric scenes for controlled
algorithm verification (brightness, contrast, denoising, sharpening, edges,
resolutions, channels, and corruption handling). They are NOT real classroom
photographs and must NOT be used to claim chair detection accuracy.

Usage:
    cd backend
    .venv/bin/python scripts/generate_test_images.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _build_base_scene(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a synthetic indoor scene with walls, floor, desks, windows, and color blocks."""
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Smooth vertical wall-to-floor gradient
    horizon = int(height * 0.56)
    for y in range(horizon):
        t = y / max(1, horizon - 1)
        b = int(165 + 25 * t)
        g = int(172 + 22 * t)
        r = int(176 + 18 * t)
        img[y, :] = (b, g, r)
    for y in range(horizon, height):
        t = (y - horizon) / max(1, height - horizon - 1)
        b = int(115 - 25 * t)
        g = int(118 - 25 * t)
        r = int(124 - 25 * t)
        img[y, :] = (b, g, r)

    # Subtle floor perspective grid lines
    vp_x, vp_y = width // 2, int(height * 0.42)
    for i in range(-3, 4):
        bx = int(width * (0.5 + i * 0.22))
        cv2.line(img, (bx, height), (vp_x + i * int(width * 0.06), horizon), (96, 98, 102), 1)
    for j in range(1, 5):
        fy = horizon + int((height - horizon) * (j / 5.0) ** 1.35)
        cv2.line(img, (0, fy), (width, fy), (96, 98, 102), 1)

    # Simulated bright window & chalkboard on back wall
    win_x1, win_y1 = int(width * 0.06), int(height * 0.10)
    win_x2, win_y2 = int(width * 0.24), int(height * 0.40)
    cv2.rectangle(img, (win_x1, win_y1), (win_x2, win_y2), (232, 236, 240), -1)
    cv2.rectangle(img, (win_x1, win_y1), (win_x2, win_y2), (90, 95, 100), 2)
    cv2.line(img, ((win_x1 + win_x2) // 2, win_y1), ((win_x1 + win_x2) // 2, win_y2), (90, 95, 100), 2)
    cv2.line(img, (win_x1, (win_y1 + win_y2) // 2), (win_x2, (win_y1 + win_y2) // 2), (90, 95, 100), 2)

    board_x1, board_y1 = int(width * 0.30), int(height * 0.12)
    board_x2, board_y2 = int(width * 0.88), int(height * 0.44)
    cv2.rectangle(img, (board_x1, board_y1), (board_x2, board_y2), (56, 78, 52), -1)
    cv2.rectangle(img, (board_x1, board_y1), (board_x2, board_y2), (72, 54, 42), 5)

    # Stylized colored seat/backrest silhouettes (geometric shapes only)
    seat_colors = [(165, 92, 48), (62, 112, 175), (84, 138, 92), (140, 88, 128)]
    row_defs = [
        (0.58, 0.11, 0.12, 4),
        (0.74, 0.15, 0.17, 3),
    ]
    thickness = max(2, width // 260)
    for row_idx, (y_frac, w_frac, h_frac, count) in enumerate(row_defs):
        cw = int(width * w_frac)
        ch = int(height * h_frac)
        gap = int(width * 0.06)
        total_w = count * cw + (count - 1) * gap
        start_x = (width - total_w) // 2
        base_y = int(height * y_frac)
        for i in range(count):
            cx = start_x + i * (cw + gap)
            color = seat_colors[(i + row_idx) % len(seat_colors)]
            dark = tuple(max(0, c - 45) for c in color)
            # Backrest
            cv2.rectangle(img, (cx, base_y), (cx + cw, base_y + int(ch * 0.55)), color, -1)
            cv2.rectangle(img, (cx, base_y), (cx + cw, base_y + int(ch * 0.55)), dark, thickness)
            # Seat cushion
            sy = base_y + int(ch * 0.55)
            cv2.rectangle(
                img,
                (cx - int(cw * 0.08), sy),
                (cx + cw + int(cw * 0.08), sy + int(ch * 0.22)),
                tuple(min(255, c + 12) for c in color),
                -1,
            )
            cv2.rectangle(
                img,
                (cx - int(cw * 0.08), sy),
                (cx + cw + int(cw * 0.08), sy + int(ch * 0.22)),
                dark,
                thickness,
            )
            # Legs
            leg_y1 = sy + int(ch * 0.22)
            leg_y2 = base_y + int(ch * 1.18)
            cv2.line(img, (cx + 4, leg_y1), (cx + 4, leg_y2), (42, 44, 48), thickness)
            cv2.line(img, (cx + cw - 4, leg_y1), (cx + cw - 4, leg_y2), (42, 44, 48), thickness)

    # Small label watermark clarifying synthetic origin
    font_scale = max(0.38, width / 1600.0)
    cv2.putText(
        img,
        "SYNTHETIC DIP TEST SCENE",
        (board_x1 + 14, board_y1 + int(height * 0.08)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (220, 232, 220),
        1,
        cv2.LINE_AA,
    )
    return img


def generate_all(output_dir: Path, seed: int = 42) -> list[Path]:
    """Generate the complete controlled synthetic test image suite."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    written: list[Path] = []

    base = _build_base_scene(640, 480)

    def _save_cv(name: str, arr: np.ndarray, params=None) -> None:
        path = output_dir / name
        ok = cv2.imwrite(str(path), arr, params or [])
        if not ok:
            raise RuntimeError(f"Failed to write test image: {path}")
        written.append(path)

    # 1. Normal lighting
    _save_cv("normal_lighting.jpg", base, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # 2. Low lighting (mean luminance roughly ~40-50)
    low_light = np.clip(base.astype(np.float32) * 0.28 + 6.0, 0, 255).astype(np.uint8)
    _save_cv("low_lighting.jpg", low_light, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # 3. Overexposed (pushed highlights with clipping)
    overexposed = np.clip(base.astype(np.float32) * 1.45 + 65.0, 0, 255).astype(np.uint8)
    _save_cv("overexposed.jpg", overexposed, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # 4. Low contrast (compressed dynamic range around mid-gray)
    low_contrast = np.clip((base.astype(np.float32) - 128.0) * 0.25 + 128.0, 0, 255).astype(
        np.uint8
    )
    _save_cv("low_contrast.jpg", low_contrast, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # 5. Gaussian noise (sigma=20)
    gauss_noise = rng.normal(0.0, 20.0, size=base.shape)
    noisy_gauss = np.clip(base.astype(np.float32) + gauss_noise, 0, 255).astype(np.uint8)
    _save_cv("gaussian_noise.png", noisy_gauss)

    # 6. Salt-and-pepper impulse noise (3% total pixels)
    noisy_sp = base.copy()
    mask = rng.random(base.shape[:2])
    noisy_sp[mask < 0.015] = 0
    noisy_sp[mask > 0.985] = 255
    _save_cv("salt_and_pepper_noise.png", noisy_sp)

    # 7. Blurred image
    blurred = cv2.GaussianBlur(base, (11, 11), sigmaX=3.5, sigmaY=3.5)
    _save_cv("blurred.jpg", blurred, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # 8. Different resolutions & WEBP format
    _save_cv("resolution_small_320x240.jpg", _build_base_scene(320, 240), [cv2.IMWRITE_JPEG_QUALITY, 92])
    _save_cv("resolution_large_1920x1080.jpg", _build_base_scene(1920, 1080), [cv2.IMWRITE_JPEG_QUALITY, 90])
    portrait = _build_base_scene(900, 1600)
    portrait_rgb = cv2.cvtColor(portrait, cv2.COLOR_BGR2RGB)
    webp_path = output_dir / "resolution_portrait_900x1600.webp"
    Image.fromarray(portrait_rgb).save(webp_path, format="WEBP", quality=90)
    written.append(webp_path)

    # 9. Grayscale PNG (single-channel 'L')
    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    gray_path = output_dir / "grayscale.png"
    Image.fromarray(gray, mode="L").save(gray_path, format="PNG")
    written.append(gray_path)

    # 10. Transparent RGBA PNG (transparent frame + translucent central corner patch)
    rgba_rgb = cv2.cvtColor(base, cv2.COLOR_BGR2RGB)
    alpha = np.full((480, 640), 255, dtype=np.uint8)
    alpha[:36, :] = 0
    alpha[-36:, :] = 0
    alpha[:, :36] = 0
    alpha[:, -36:] = 0
    alpha[36:110, 36:160] = 128
    rgba = np.dstack((rgba_rgb, alpha))
    rgba_path = output_dir / "transparent_rgba.png"
    Image.fromarray(rgba, mode="RGBA").save(rgba_path, format="PNG")
    written.append(rgba_path)

    # 11. Corrupted image file
    corrupted_path = output_dir / "corrupted.jpg"
    corrupted_path.write_bytes(b"\xff\xd8\xff\xe0CORRUPTED_NOT_A_VALID_JPEG_PAYLOAD_123456")
    written.append(corrupted_path)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic test images for ChairVision Phase 2 DIP verification."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "test_images",
        help="Directory where synthetic test images will be written.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for noise generation.")
    args = parser.parse_args()

    files = generate_all(args.output_dir, seed=args.seed)
    print(f"Generated {len(files)} synthetic test assets in {args.output_dir}:")
    for p in files:
        print(f"  - {p.name} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
