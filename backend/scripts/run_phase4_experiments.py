"""Run comprehensive Phase 4 experiments, comparisons, accuracy reports, and benchmarks.

Executes cleanly in bounded stages:
1. Per-image comparison across ALL evaluation images (18 classroom + 5 negative):
   - A. Baseline 640 global (ADAPTIVE DIP)
   - B. Global 960
   - C. Global 1280
   - D. Tiled (original-res tiles, tile_size=640, overlap=0.20)
   - E. Fused Global+Tiled (original-res)
   - F. AUTO profile
   Saves individual outputs + comparison.png + JSON/CSV reports + contact sheet.
2. Staged tiled & calibration sweep on calibration split ONLY (no holdout leakage!):
   - Tile sizes: 640, 960; overlaps: 0.15, 0.20, 0.25
   - Confidence sweep: 0.15, 0.20, 0.25, 0.30, 0.35, 0.45
   - NMS IoU sweep: 0.40, 0.45, 0.50, 0.55, 0.60
   - Original-res tiled vs. resized-1280 tiled comparison on classroom_01.jpg
3. Negative image verification across all profiles & tiled/fused strategies.
4. CPU & Apple MPS performance benchmark including tile extraction, inference,
   fusion, annotation, total latency, and peak RSS memory (MB).
5. Holdout accuracy evaluation (verified entries ONLY; unverified marked null).
"""

from __future__ import annotations

import csv
import json
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.core.config import (
    DetectionProfile,
    DetectionStrategy,
    DevicePreference,
    ProcessingMode,
)
from app.schemas.detection import DetectionConfig
from app.services.detection_service import DetectionService
from app.services.model_service import ModelService
from app.services.preprocessing_service import PreprocessingService
from app.services.profile_service import ProfileDetectionService
from app.services.tiling_service import TiledDetectionService
from app.utils.evaluation import evaluate_count, evaluate_dataset_counts
from app.utils.image_filters import resize_aspect_ratio
from app.utils.image_validator import validate_and_decode_file
from app.utils.visualization import (
    build_side_by_side_comparison,
    draw_fusion_diagnostic,
    draw_tile_grid_diagnostic,
)


def _peak_rss_mb() -> float:
    """Return process peak RSS memory in MB (macOS ru_maxrss is bytes, Linux KB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024.0 * 1024.0), 2)
    return round(rss / 1024.0, 2)


def _save_contact_sheet(
    items: List[Tuple[str, Path, str]],
    output_path: Path,
    cols: int = 4,
    tile_w: int = 440,
    tile_h: int = 280,
) -> None:
    if not items:
        return
    hdr_h = 34
    rows = (len(items) + cols - 1) // cols
    sheet = np.full((rows * (tile_h + hdr_h), cols * tile_w, 3), 24, dtype=np.uint8)
    for idx, (label, path, sublabel) in enumerate(items):
        img = cv2.imread(str(path))
        if img is None:
            continue
        r, c = idx // cols, idx % cols
        y0, x0 = r * (tile_h + hdr_h), c * tile_w
        ih, iw = img.shape[:2]
        scale = min(tile_w / max(1, iw), tile_h / max(1, ih))
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        res = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        tile = np.full((tile_h, tile_w, 3), 18, dtype=np.uint8)
        ty, tx = (tile_h - nh) // 2, (tile_w - nw) // 2
        tile[ty : ty + nh, tx : tx + nw] = res
        sheet[y0 : y0 + hdr_h, x0 : x0 + tile_w] = (34, 38, 44)
        cv2.putText(sheet, f"{label} | {sublabel}", (x0 + 8, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 245, 245), 1, cv2.LINE_AA)
        sheet[y0 + hdr_h : y0 + hdr_h + tile_h, x0 : x0 + tile_w] = tile
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])


def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    out_root = _BACKEND_DIR / "results" / "phase4"
    out_root.mkdir(parents=True, exist_ok=True)

    ann_path = _BACKEND_DIR / "test_images" / "evaluation" / "annotations.json"
    ann_data = json.loads(ann_path.read_text(encoding="utf-8"))
    entries = ann_data["entries"]

    model_service = ModelService()
    model_service.load()
    warm_dev, cold_ms, warm_warn = model_service.warmup(
        device_preference=DevicePreference.AUTO, imgsz=640
    )
    print(f"Model loaded (init={model_service.init_time_ms:.1f}ms, device={warm_dev}, cold={cold_ms:.1f}ms, rss={_peak_rss_mb()}MB)")
    if warm_warn:
        print(f"  [WARN] {warm_warn}")

    prep_service = PreprocessingService()
    det_service = DetectionService(model_service=model_service)
    tiling_service = TiledDetectionService(detection_service=det_service)
    profile_service = ProfileDetectionService(
        detection_service=det_service, tiling_service=tiling_service
    )

    # ==========================================================================
    # 1. FULL COMPARISON ACROSS ALL 23 EVALUATION IMAGES (18 classroom + 5 neg)
    # ==========================================================================
    print("\n=== 1. Running Phase 4 comparison on all 23 evaluation images ===")
    comp_rows: List[Dict[str, Any]] = []
    accuracy_rows: List[Dict[str, Any]] = []
    sheet_items: List[Tuple[str, Path, str]] = []
    neg_matrix: List[Dict[str, Any]] = []

    cfg_640 = DetectionConfig(imgsz=640, confidence_threshold=0.25, iou_threshold=0.45, device=DevicePreference.AUTO)
    cfg_960 = DetectionConfig(imgsz=960, confidence_threshold=0.25, iou_threshold=0.45, device=DevicePreference.AUTO)
    cfg_1280 = DetectionConfig(imgsz=1280, confidence_threshold=0.25, iou_threshold=0.45, device=DevicePreference.AUTO)

    for entry in entries:
        fname = entry["filename"]
        stem = Path(fname).stem
        abs_path = _BACKEND_DIR / entry["relative_path"]
        img_out = out_root / stem
        img_out.mkdir(parents=True, exist_ok=True)

        validated = validate_and_decode_file(abs_path)
        orig_bgr = validated.image_bgr
        cv2.imwrite(str(img_out / "original.png"), orig_bgr)

        # A. Baseline 640 global (ADAPTIVE DIP)
        prep = prep_service.process_file(abs_path, mode=ProcessingMode.ADAPTIVE)
        base_out = det_service.detect_image(
            prep.enhanced_image,
            config=cfg_640,
            coordinate_transform=prep.metadata.coordinate_transform,
            annotation_base_image=orig_bgr if prep.metadata.coordinate_transform.resized else prep.enhanced_image,
            title_prefix="BASELINE 640",
        )
        cv2.imwrite(str(img_out / "baseline_detected.png"), base_out.annotated_image)

        # B. Global 960 (original resolution)
        g960_out = det_service.detect_image(orig_bgr, config=cfg_960, title_prefix="GLOBAL 960")
        cv2.imwrite(str(img_out / "global_960.png"), g960_out.annotated_image)

        # C. Global 1280 (original resolution)
        g1280_out = det_service.detect_image(orig_bgr, config=cfg_1280, title_prefix="GLOBAL 1280")
        cv2.imwrite(str(img_out / "global_1280.png"), g1280_out.annotated_image)

        # D. Tiled (original-res, tile_size=640, overlap=0.20)
        tiled_res = tiling_service.detect(
            orig_bgr, config=cfg_640, strategy=DetectionStrategy.TILED,
            tile_size=640, overlap_x=0.20, overlap_y=0.20, title_prefix="TILED 640",
        )
        cv2.imwrite(str(img_out / "tiled_detected.png"), tiled_res.output.annotated_image)

        # E. Fused Global + Tiled (original-res)
        fused_res = tiling_service.detect(
            orig_bgr, config=cfg_640, strategy=DetectionStrategy.FUSED,
            tile_size=640, overlap_x=0.20, overlap_y=0.20, title_prefix="FUSED 640",
        )
        cv2.imwrite(str(img_out / "fused_detected.png"), fused_res.output.annotated_image)

        # Separate diagnostic overlays for tiled/fused images
        if len(fused_res.diagnostics.tiles) > 1:
            diag_tiles = draw_tile_grid_diagnostic(
                orig_bgr, fused_res.diagnostics.tiles, fused_res.output.metadata.detections
            )
            diag_fusion = draw_fusion_diagnostic(
                orig_bgr, fused_res.output.metadata.detections, fused_res.diagnostics.suppressed_boxes
            )
            cv2.imwrite(str(img_out / "diagnostic_tiles.png"), diag_tiles)
            cv2.imwrite(str(img_out / "diagnostic_fusion.png"), diag_fusion)

        # F. AUTO profile (selected adaptive strategy)
        opt_res = profile_service.detect_with_profile(orig_bgr, DetectionProfile.AUTO)
        cv2.imwrite(str(img_out / "optimized_detected.png"), opt_res.output.annotated_image)

        # Side-by-side Baseline vs Optimized
        comp_img = build_side_by_side_comparison(
            base_out.annotated_image,
            opt_res.output.annotated_image,
            summary_text=(
                f"{fname} | Baseline 640: {base_out.total_chairs} -> "
                f"AUTO ({opt_res.selected_strategy.value}/{opt_res.actual_imgsz}): {opt_res.output.total_chairs} | "
                f"Fused: {fused_res.output.total_chairs} ({fused_res.output.metadata.suppressed_duplicates_count} dups suppressed)"
            ),
        )
        cv2.imwrite(str(img_out / "comparison.png"), comp_img)

        actual_cnt = entry["actual_count"]
        verified = entry["verification_status"] == "verified" and actual_cnt is not None
        base_err = evaluate_count(actual_cnt, base_out.total_chairs).signed_error if verified else None
        opt_err = evaluate_count(actual_cnt, opt_res.output.total_chairs).signed_error if verified else None

        det_json = {
            "baseline_640": base_out.to_metadata_dict(),
            "global_960": g960_out.to_metadata_dict(),
            "global_1280": g1280_out.to_metadata_dict(),
            "tiled_640": tiled_res.output.to_metadata_dict(),
            "fused_640": fused_res.output.to_metadata_dict(),
            "auto_profile": opt_res.output.to_metadata_dict(),
        }
        (img_out / "detections.json").write_text(json.dumps(det_json, indent=2), encoding="utf-8")

        row = {
            "filename": fname,
            "split": entry["split"],
            "group": entry["group"],
            "dimensions": f"{validated.width}x{validated.height}",
            "verification_status": entry["verification_status"],
            "actual_count": actual_cnt,
            "baseline_640_count": base_out.total_chairs,
            "global_960_count": g960_out.total_chairs,
            "global_1280_count": g1280_out.total_chairs,
            "tiled_640_count": tiled_res.output.total_chairs,
            "fused_640_count": fused_res.output.total_chairs,
            "fused_pre_count": fused_res.output.metadata.pre_fusion_count,
            "fused_suppressed_dups": fused_res.output.metadata.suppressed_duplicates_count,
            "auto_count": opt_res.output.total_chairs,
            "auto_strategy": opt_res.selected_strategy.value,
            "auto_imgsz": opt_res.actual_imgsz,
            "auto_tiles": opt_res.tiles_processed,
            "baseline_signed_error": base_err,
            "auto_signed_error": opt_err,
            "baseline_mean_conf": base_out.metadata.mean_confidence,
            "auto_mean_conf": opt_res.output.metadata.mean_confidence,
            "device": opt_res.output.metadata.inference_device,
            "baseline_inf_ms": base_out.metadata.inference_time_ms,
            "fused_inf_ms": fused_res.output.metadata.inference_time_ms,
            "auto_total_ms": opt_res.total_processing_time_ms,
        }
        comp_rows.append(row)
        (img_out / "metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")

        accuracy_rows.append(
            {
                "filename": fname,
                "split": entry["split"],
                "verification_status": entry["verification_status"],
                "actual_count": actual_cnt,
                "baseline_640_pred": base_out.total_chairs,
                "global_960_pred": g960_out.total_chairs,
                "global_1280_pred": g1280_out.total_chairs,
                "tiled_640_pred": tiled_res.output.total_chairs,
                "fused_640_pred": fused_res.output.total_chairs,
                "auto_pred": opt_res.output.total_chairs,
                "baseline_error": base_err,
                "auto_error": opt_err,
                "precision": None,
                "recall": None,
                "f1_score": None,
            }
        )

        sheet_items.append(
            (stem, img_out / "optimized_detected.png", f"B:{base_out.total_chairs} F:{fused_res.output.total_chairs} A:{opt_res.output.total_chairs}")
        )
        print(
            f"  [{entry['split']:<11}] {fname:<18} | B640={base_out.total_chairs:>2} "
            f"G960={g960_out.total_chairs:>2} G1280={g1280_out.total_chairs:>2} "
            f"T640={tiled_res.output.total_chairs:>2} F640={fused_res.output.total_chairs:>2} "
            f"(sup={fused_res.output.metadata.suppressed_duplicates_count:>2}) "
            f"AUTO={opt_res.output.total_chairs:>2} ({opt_res.selected_strategy.value}/{opt_res.actual_imgsz})"
        )

        # Negative test profile sweep
        if entry["group"] == "negative":
            neg_entry = {"filename": fname, "actual_count": actual_cnt}
            for prof in DetectionProfile:
                pr = profile_service.detect_with_profile(orig_bgr, prof)
                neg_entry[f"profile_{prof.value}"] = pr.output.total_chairs
            neg_entry["tiled_640"] = tiled_res.output.total_chairs
            neg_entry["fused_640"] = fused_res.output.total_chairs
            neg_matrix.append(neg_entry)

    _write_csv(comp_rows, out_root / "comparison_summary.csv")
    (out_root / "comparison_summary.json").write_text(json.dumps(comp_rows, indent=2), encoding="utf-8")
    _write_csv(accuracy_rows, out_root / "accuracy_report.csv")

    # Verified aggregate accuracy summary (overall + calibration vs holdout)
    def _agg(subset_rows: List[Dict[str, Any]], pred_key: str) -> Dict[str, Any]:
        res = evaluate_dataset_counts(
            [(r["actual_count"], r[pred_key], r["verification_status"]) for r in subset_rows]
        )
        return res.__dict__

    acc_summary = {
        "disclaimer": (
            "Quantitative accuracy metrics are computed strictly over independently verified "
            "entries only (1 verified positive + 5 verified negative = 6 total). "
            "No bounding-box Precision/Recall/F1 is computed without verified bboxes (marked null)."
        ),
        "overall": {
            k: _agg(accuracy_rows, k)
            for k in ("baseline_640_pred", "global_960_pred", "global_1280_pred", "tiled_640_pred", "fused_640_pred", "auto_pred")
        },
        "calibration_verified": {
            k: _agg([r for r in accuracy_rows if r["split"] == "calibration"], k)
            for k in ("baseline_640_pred", "global_960_pred", "global_1280_pred", "tiled_640_pred", "fused_640_pred", "auto_pred")
        },
        "holdout_verified": {
            k: _agg([r for r in accuracy_rows if r["split"] == "holdout"], k)
            for k in ("baseline_640_pred", "global_960_pred", "global_1280_pred", "tiled_640_pred", "fused_640_pred", "auto_pred")
        },
        "negative_matrix": neg_matrix,
        "entries": accuracy_rows,
    }
    (out_root / "accuracy_report.json").write_text(json.dumps(acc_summary, indent=2), encoding="utf-8")
    _save_contact_sheet(sheet_items, out_root / "contact_sheet.jpg")

    # ==========================================================================
    # 2. CALIBRATION-ONLY STAGED SWEEPS (NO HOLDOUT LEAKAGE!)
    # ==========================================================================
    print("\n=== 2. Running calibration-only staged sweeps (tiling, conf, IoU, resize vs orig) ===")
    cal_c1 = validate_and_decode_file(_BACKEND_DIR / "test_images/classrooms/classroom_01.jpg").image_bgr
    cal_c10 = validate_and_decode_file(_BACKEND_DIR / "test_images/classrooms/classroom_10.jpg").image_bgr
    cal_c13 = validate_and_decode_file(_BACKEND_DIR / "test_images/classrooms/classroom_13.jpg").image_bgr
    cal_subset = [("classroom_01.jpg", cal_c1), ("classroom_10.jpg", cal_c10), ("classroom_13.jpg", cal_c13)]

    tiling_sweep: List[Dict[str, Any]] = []
    for ts in (640, 960):
        for ov in (0.15, 0.20, 0.25):
            r = tiling_service.detect(
                cal_c1, config=cfg_640, strategy=DetectionStrategy.FUSED,
                tile_size=ts, overlap_x=ov, overlap_y=ov, annotate=False,
            )
            tiling_sweep.append({
                "image": "classroom_01.jpg",
                "tile_size": ts,
                "overlap": ov,
                "tiles_processed": r.output.metadata.tiles_processed,
                "pre_fusion_count": r.output.metadata.pre_fusion_count,
                "suppressed_duplicates": r.output.metadata.suppressed_duplicates_count,
                "final_count": r.output.total_chairs,
                "mean_conf": r.output.metadata.mean_confidence,
                "total_ms": r.output.metadata.total_processing_time_ms,
            })

    # Original-resolution tiled vs resized-1280 tiled on classroom_01.jpg (4032x3024)
    c1_resized = resize_aspect_ratio(cal_c1, max_dimension=1280).image
    r_orig_tiled = tiling_service.detect(cal_c1, config=cfg_640, strategy=DetectionStrategy.FUSED, tile_size=640, overlap_x=0.20, overlap_y=0.20, annotate=False)
    r_res_tiled = tiling_service.detect(c1_resized, config=cfg_640, strategy=DetectionStrategy.FUSED, tile_size=640, overlap_x=0.20, overlap_y=0.20, annotate=False)
    resize_vs_native_tiled = {
        "image": "classroom_01.jpg",
        "native_4032x3024_fused": {"count": r_orig_tiled.output.total_chairs, "tiles": r_orig_tiled.output.metadata.tiles_processed, "mean_conf": r_orig_tiled.output.metadata.mean_confidence, "ms": r_orig_tiled.output.metadata.total_processing_time_ms},
        "resized_1280x960_fused": {"count": r_res_tiled.output.total_chairs, "tiles": r_res_tiled.output.metadata.tiles_processed, "mean_conf": r_res_tiled.output.metadata.mean_confidence, "ms": r_res_tiled.output.metadata.total_processing_time_ms},
    }

    conf_sweep: List[Dict[str, Any]] = []
    for conf in (0.15, 0.20, 0.25, 0.30, 0.35, 0.45):
        c_cfg = DetectionConfig(imgsz=960, confidence_threshold=conf, iou_threshold=0.45, device=DevicePreference.AUTO)
        cnts, confs = [], []
        for _n, im in cal_subset:
            d = det_service.detect_image(im, config=c_cfg, annotate=False)
            cnts.append(d.total_chairs)
            if d.metadata.mean_confidence is not None:
                confs.append(d.metadata.mean_confidence)
        conf_sweep.append({"confidence": conf, "imgsz": 960, "avg_count": round(statistics.mean(cnts), 2), "avg_mean_conf": round(statistics.mean(confs), 4) if confs else None})

    iou_sweep: List[Dict[str, Any]] = []
    for iou in (0.40, 0.45, 0.50, 0.55, 0.60):
        i_cfg = DetectionConfig(imgsz=960, confidence_threshold=0.25, iou_threshold=iou, device=DevicePreference.AUTO)
        cnts, confs = [], []
        for _n, im in cal_subset:
            d = det_service.detect_image(im, config=i_cfg, annotate=False)
            cnts.append(d.total_chairs)
            if d.metadata.mean_confidence is not None:
                confs.append(d.metadata.mean_confidence)
        iou_sweep.append({"iou": iou, "imgsz": 960, "avg_count": round(statistics.mean(cnts), 2), "avg_mean_conf": round(statistics.mean(confs), 4) if confs else None})

    # ==========================================================================
    # 3. CPU & MPS STRATEGY BENCHMARK + MEMORY
    # ==========================================================================
    print("\n=== 3. Benchmarking CPU & MPS strategies (with peak RSS memory) ===")
    bench_rows: List[Dict[str, Any]] = []
    devices = [DevicePreference.CPU]
    if ModelService.mps_available():
        devices.append(DevicePreference.MPS)

    bench_images = [("classroom_01.jpg", cal_c1), ("classroom_10.jpg", cal_c10)]
    for dev in devices:
        for label, strat, imgsz in (
            ("global_640", DetectionStrategy.GLOBAL, 640),
            ("global_960", DetectionStrategy.GLOBAL, 960),
            ("global_1280", DetectionStrategy.GLOBAL, 1280),
            ("tiled_640", DetectionStrategy.TILED, 640),
            ("fused_640", DetectionStrategy.FUSED, 640),
        ):
            b_cfg = DetectionConfig(imgsz=imgsz, device=dev, confidence_threshold=0.25, iou_threshold=0.45)
            # Warm-up
            tiling_service.detect(cal_c10, config=b_cfg, strategy=strat, annotate=False)
            times: List[float] = []
            for _n, im in bench_images:
                for _ in range(3):
                    r = tiling_service.detect(im, config=b_cfg, strategy=strat, annotate=False)
                    times.append(r.output.metadata.total_processing_time_ms or 0.0)
                    actual_d = r.output.metadata.inference_device
            bench_rows.append({
                "device": actual_d,
                "strategy": label,
                "imgsz": imgsz,
                "warm_avg_ms": round(statistics.mean(times), 2),
                "warm_median_ms": round(statistics.median(times), 2),
                "warm_min_ms": round(min(times), 2),
                "warm_max_ms": round(max(times), 2),
                "peak_rss_mb": _peak_rss_mb(),
            })
            print(
                f"  [{actual_d.upper():<3}] {label:<12} | avg={statistics.mean(times):>6.1f}ms "
                f"med={statistics.median(times):>6.1f}ms | peak_rss={_peak_rss_mb():.1f} MB"
            )

    experiments_payload = {
        "disclaimer": "All parameter sweeps use calibration split only; recommendations are preliminary pending larger verified ground truth.",
        "tiling_sweep_classroom_01": tiling_sweep,
        "resize_vs_native_tiled": resize_vs_native_tiled,
        "confidence_sweep_cal_imgsz960": conf_sweep,
        "iou_sweep_cal_imgsz960": iou_sweep,
        "benchmarks": bench_rows,
        "peak_rss_mb": _peak_rss_mb(),
    }
    (out_root / "experiments_summary.json").write_text(
        json.dumps(experiments_payload, indent=2), encoding="utf-8"
    )
    print(f"\nPhase 4 experiments complete. Peak RSS: {_peak_rss_mb():.1f} MB")
    print(f"Outputs written to: {out_root}")


if __name__ == "__main__":
    main()
