"""CLI runner for testing the ChairVision Phase 2 DIP preprocessing pipeline.

Examples:
    cd backend
    .venv/bin/python scripts/test_preprocessing.py --image test_images/low_lighting.jpg --mode adaptive
    .venv/bin/python scripts/test_preprocessing.py --image test_images/low_lighting.jpg --mode all
    .venv/bin/python scripts/test_preprocessing.py --batch-dir test_images --mode adaptive --output-dir results/batch
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

# Ensure `backend/` is importable regardless of current working directory.
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.core.config import ProcessingMode
from app.core.exceptions import ChairVisionError
from app.schemas.preprocessing import HistogramSchema, PreprocessingResult
from app.services.preprocessing_service import PreprocessingService

_SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _fit_panel(image: np.ndarray, panel_w: int, panel_h: int) -> np.ndarray:
    """Convert any 2D/3D image to BGR and letterbox into (panel_h, panel_w)."""
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        bgr = image

    h, w = bgr.shape[:2]
    scale = min(panel_w / max(1, w), panel_h / max(1, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=interp)

    canvas = np.full((panel_h, panel_w, 3), 24, dtype=np.uint8)
    y_off = (panel_h - new_h) // 2
    x_off = (panel_w - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def _render_histogram_panel(
    orig_hist: HistogramSchema,
    enh_hist: HistogramSchema,
    panel_w: int,
    panel_h: int,
) -> np.ndarray:
    """Render an overlaid original vs. enhanced brightness histogram panel."""
    canvas = np.full((panel_h, panel_w, 3), 245, dtype=np.uint8)
    pad_l, pad_r, pad_t, pad_b = 42, 16, 28, 34
    plot_w = panel_w - pad_l - pad_r
    plot_h = panel_h - pad_t - pad_b

    orig_norm = np.array(orig_hist.normalized, dtype=np.float32)
    enh_norm = np.array(enh_hist.normalized, dtype=np.float32)
    peak = max(float(np.max(orig_norm)), float(np.max(enh_norm)), 1e-6)

    # Axes & subtle grid
    cv2.rectangle(
        canvas, (pad_l, pad_t), (pad_l + plot_w, pad_t + plot_h), (210, 210, 210), 1
    )
    for frac in (0.25, 0.5, 0.75):
        gy = int(pad_t + plot_h * (1.0 - frac))
        cv2.line(canvas, (pad_l, gy), (pad_l + plot_w, gy), (228, 228, 228), 1)
    for val in (0, 64, 128, 192, 255):
        gx = int(pad_l + (val / 255.0) * plot_w)
        cv2.putText(
            canvas,
            str(val),
            (gx - 10, pad_t + plot_h + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (70, 70, 70),
            1,
            cv2.LINE_AA,
        )

    def _to_polyline(values: np.ndarray) -> np.ndarray:
        pts = []
        bins = len(values)
        for i, v in enumerate(values):
            x = int(pad_l + (i / max(1, bins - 1)) * plot_w)
            y = int(pad_t + plot_h - (min(float(v) / peak, 1.0) * plot_h))
            pts.append((x, y))
        return np.array(pts, dtype=np.int32).reshape(-1, 1, 2)

    orig_pts = _to_polyline(orig_norm)
    enh_pts = _to_polyline(enh_norm)

    # Fill original histogram subtly, draw crisp lines for both
    orig_poly = np.vstack([
        np.array([[[pad_l, pad_t + plot_h]]], dtype=np.int32),
        orig_pts,
        np.array([[[pad_l + plot_w, pad_t + plot_h]]], dtype=np.int32),
    ])
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [orig_poly], (185, 185, 185))
    cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0, canvas)

    cv2.polylines(canvas, [orig_pts], False, (95, 95, 95), 2, cv2.LINE_AA)
    cv2.polylines(canvas, [enh_pts], False, (205, 100, 30), 2, cv2.LINE_AA)

    # Mean luminance vertical dashed-like markers
    for mean_val, color in ((orig_hist.mean, (95, 95, 95)), (enh_hist.mean, (205, 100, 30))):
        mx = int(pad_l + (np.clip(mean_val, 0, 255) / 255.0) * plot_w)
        cv2.line(canvas, (mx, pad_t), (mx, pad_t + plot_h), color, 1, cv2.LINE_AA)

    # Legend with subtle translucent white background so mean lines don't obscure text
    leg_bg = canvas.copy()
    cv2.rectangle(leg_bg, (pad_l + 4, pad_t + 3), (pad_l + 212, pad_t + 38), (255, 255, 255), -1)
    cv2.addWeighted(leg_bg, 0.85, canvas, 0.15, 0, canvas)
    cv2.rectangle(canvas, (pad_l + 4, pad_t + 3), (pad_l + 212, pad_t + 38), (210, 210, 210), 1)
    cv2.putText(
        canvas,
        f"Orig (mu={orig_hist.mean:.1f}, sd={orig_hist.std:.1f})",
        (pad_l + 8, pad_t + 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (70, 70, 70),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Enh  (mu={enh_hist.mean:.1f}, sd={enh_hist.std:.1f})",
        (pad_l + 8, pad_t + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (195, 90, 20),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Intensity (0-255)",
        (pad_l + plot_w // 2 - 48, panel_h - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _add_header(panel: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    """Attach a crisp dark header bar above a panel."""
    bar_h = 44
    bar = np.full((bar_h, panel.shape[1], 3), 38, dtype=np.uint8)
    cv2.putText(
        bar, title, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 1, cv2.LINE_AA
    )
    cv2.putText(
        bar, subtitle, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (190, 210, 225), 1, cv2.LINE_AA
    )
    return np.vstack((bar, panel))


def build_comparison_image(result: PreprocessingResult) -> np.ndarray:
    """Compose a labeled 2x3 comparison grid of all preprocessing outputs."""
    m = result.metadata
    oq = m.original_quality
    eq = m.enhanced_quality
    panel_w, panel_h = 480, 320

    p1 = _add_header(
        _fit_panel(result.original_image, panel_w, panel_h),
        f"1. Original ({oq.width}x{oq.height})",
        f"lum={oq.mean_luminance:.1f} ({oq.brightness_class}) | std={oq.contrast_std:.1f} | lap={oq.sharpness_laplacian_var:.1f} | n={oq.noise_sigma:.2f}",
    )
    applied_str = ", ".join(m.applied_algorithms)
    if len(applied_str) > 52:
        applied_str = applied_str[:49] + "..."
    p2 = _add_header(
        _fit_panel(result.enhanced_image, panel_w, panel_h),
        f"2. Enhanced [{m.selected_mode.value.upper()}] ({eq.width}x{eq.height})",
        f"lum={eq.mean_luminance:.1f} | std={eq.contrast_std:.1f} | lap={eq.sharpness_laplacian_var:.1f} | {m.total_processing_time_ms:.1f} ms",
    )
    p3 = _add_header(
        _fit_panel(result.grayscale_image, panel_w, panel_h),
        "3. Grayscale (BT.601)",
        "Analysis channel only (not primary YOLO input)",
    )
    canny_params = m.algorithm_parameters.get("canny_edge_detection", {})
    p4 = _add_header(
        _fit_panel(result.canny_edge_map, panel_w, panel_h),
        "4. Canny Edge Map",
        f"t_low={canny_params.get('lower_threshold')} t_high={canny_params.get('upper_threshold')} (analysis only)",
    )
    morph_params = m.algorithm_parameters.get("morphological_edge_analysis", {})
    p5 = _add_header(
        _fit_panel(result.morphological_edge_map, panel_w, panel_h),
        "5. Morphological Edge Map",
        f"open+close k={morph_params.get('kernel_size')} | applied: {applied_str}",
    )
    p6 = _add_header(
        _render_histogram_panel(
            m.original_histograms.grayscale,
            m.enhanced_histograms.grayscale,
            panel_w,
            panel_h,
        ),
        "6. Brightness Histograms (Grayscale)",
        f"Orig vs Enhanced LAB/BT.601 (mode={m.selected_mode.value})",
    )

    row1 = np.hstack((p1, p2, p3))
    row2 = np.hstack((p4, p5, p6))
    grid = np.vstack((row1, row2))
    return grid


def save_outputs(
    result: PreprocessingResult,
    out_dir: Path,
    export_json: bool = True,
) -> Path:
    """Persist intermediate outputs, comparison grid, and optional JSON metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "original.png"), result.original_image)
    cv2.imwrite(str(out_dir / "enhanced.png"), result.enhanced_image)
    cv2.imwrite(str(out_dir / "grayscale.png"), result.grayscale_image)
    cv2.imwrite(str(out_dir / "canny_edges.png"), result.canny_edge_map)
    cv2.imwrite(str(out_dir / "morphological_edges.png"), result.morphological_edge_map)

    comparison = build_comparison_image(result)
    comp_path = out_dir / "comparison.png"
    cv2.imwrite(str(comp_path), comparison)

    if export_json:
        json_path = out_dir / "metrics.json"
        json_path.write_text(
            json.dumps(result.to_metadata_dict(include_histograms=True), indent=2),
            encoding="utf-8",
        )
    return comp_path


def _resolve_modes(mode_arg: str) -> List[ProcessingMode]:
    normalized = mode_arg.strip().lower()
    if normalized == "all":
        return list(ProcessingMode)
    try:
        return [ProcessingMode(normalized)]
    except ValueError as exc:
        choices = ", ".join([m.value for m in ProcessingMode] + ["all"])
        raise SystemExit(f"Invalid --mode '{mode_arg}'. Choices: {choices}") from exc


def _collect_images(image_path: Path | None, batch_dir: Path | None) -> List[Path]:
    if image_path and batch_dir:
        raise SystemExit("Specify either --image or --batch-dir, not both.")
    if not image_path and not batch_dir:
        raise SystemExit("Provide either --image <path> or --batch-dir <dir>.")
    if image_path:
        return [image_path]
    assert batch_dir is not None
    if not batch_dir.is_dir():
        raise SystemExit(f"--batch-dir does not exist or is not a directory: {batch_dir}")
    return sorted(
        p for p in batch_dir.iterdir() if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTENSIONS
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ChairVision Phase 2 DIP preprocessing pipeline on one or more images."
    )
    parser.add_argument("--image", type=Path, help="Path to a single input image.")
    parser.add_argument("--batch-dir", type=Path, help="Directory of images for batch processing.")
    parser.add_argument(
        "--mode",
        type=str,
        default="adaptive",
        help="Processing mode: original, balanced, low_light, adaptive, or all.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_BACKEND_DIR / "results" / "preprocessing",
        help="Directory to write processed outputs and comparison images.",
    )
    parser.add_argument(
        "--no-json",
        action="store_true",
        help="Skip exporting per-run metrics.json files.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to write a compact summary JSON across all runs.",
    )
    args = parser.parse_args()

    modes = _resolve_modes(args.mode)
    images = _collect_images(args.image, args.batch_dir)
    if not images:
        raise SystemExit("No supported image files found.")

    service = PreprocessingService()
    summary_records: List[dict] = []
    failures: List[Tuple[str, str]] = []

    for img_path in images:
        for mode in modes:
            run_dir = args.output_dir / img_path.stem / mode.value
            try:
                result = service.process_file(img_path, mode=mode)
                comp_path = save_outputs(result, run_dir, export_json=not args.no_json)
                m = result.metadata
                oq, eq = m.original_quality, m.enhanced_quality
                print(
                    f"[OK] {img_path.name} | mode={mode.value:<9} | "
                    f"dim={oq.width}x{oq.height}->{eq.width}x{eq.height} | "
                    f"lum={oq.mean_luminance:.1f}->{eq.mean_luminance:.1f} | "
                    f"std={oq.contrast_std:.1f}->{eq.contrast_std:.1f} | "
                    f"lap={oq.sharpness_laplacian_var:.1f}->{eq.sharpness_laplacian_var:.1f} | "
                    f"noise={oq.noise_sigma:.2f}->{eq.noise_sigma:.2f} | "
                    f"time={m.total_processing_time_ms:.1f}ms | "
                    f"applied={m.applied_algorithms} | out={comp_path}"
                )
                summary_records.append(
                    {
                        "image": img_path.name,
                        "mode": mode.value,
                        "status": "ok",
                        "applied_algorithms": m.applied_algorithms,
                        "algorithm_parameters": m.algorithm_parameters,
                        "original_dimensions": [oq.width, oq.height],
                        "processed_dimensions": [eq.width, eq.height],
                        "original_quality": oq.model_dump(),
                        "enhanced_quality": eq.model_dump(),
                        "algorithm_timings_ms": m.algorithm_timings_ms,
                        "total_processing_time_ms": m.total_processing_time_ms,
                        "warnings": m.warnings,
                        "comparison_image": str(comp_path),
                    }
                )
            except ChairVisionError as exc:
                print(f"[REJECTED] {img_path.name} | mode={mode.value:<9} | {exc.code}: {exc.message}")
                failures.append((img_path.name, f"{exc.code}: {exc.message}"))
                summary_records.append(
                    {
                        "image": img_path.name,
                        "mode": mode.value,
                        "status": "rejected",
                        "error_code": exc.code,
                        "error_message": exc.message,
                    }
                )

    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary_records, indent=2), encoding="utf-8")
        print(f"Wrote summary JSON to {args.summary_json}")

    print(
        f"\nCompleted {len(summary_records) - len(failures)} successful run(s), "
        f"{len(failures)} rejected/failed."
    )


if __name__ == "__main__":
    main()
