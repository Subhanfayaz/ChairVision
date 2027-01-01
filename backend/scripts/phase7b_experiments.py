"""Phase 7B controlled baseline experiments on the existing ChairVision dataset.

Records baseline results BEFORE modifying any detection/tiling/profile code:
- All 23 images across global_640, global_960, global_1280, tiled_640, fused_640
- Calibration-only confidence sweep (0.15, 0.20, 0.25, 0.30, 0.35)
- Calibration-only NMS IoU sweep (0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
- Same-size DIP mode comparison (original vs adaptive vs balanced vs low_light)
- Diagnostic fusion statistics (raw_global, raw_tile, pre_fusion, suppressed, kept)
- Current AUTO profile decisions (exposing the >=8 escalation inconsistency!)

Saves structured JSON/CSV under backend/results/phase7b/baseline/.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import cv2
import numpy as np

from app.core.config import (
    DetectionProfile,
    DetectionStrategy,
    DevicePreference,
    PreprocessingConfig,
    ProcessingMode,
)
from app.schemas.detection import DetectionConfig
from app.services.detection_service import DetectionService
from app.services.model_service import ModelService
from app.services.preprocessing_service import PreprocessingService
from app.services.profile_service import ProfileDetectionService
from app.services.tiling_service import TiledDetectionService
from app.utils.bounding_boxes import compute_iou
from app.utils.evaluation import evaluate_dataset_counts
from app.utils.visualization import draw_fusion_diagnostic, draw_tile_grid_diagnostic

ANNOTATIONS_PATH = BACKEND_DIR / "test_images" / "evaluation" / "annotations.json"
OUT_DIR = BACKEND_DIR / "results" / "phase7b" / "baseline"


def _containment(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    m = min(aa, ab)
    return inter / m if m > 0 else 0.0


def _analyze_remaining_overlaps(detections) -> Dict[str, int]:
    """Count surviving pairs that look like potential duplicates/fragments."""
    high_iou_040 = 0
    high_ios_075 = 0
    high_ios_085 = 0
    n = len(detections)
    for i in range(n):
        a = (detections[i].x1, detections[i].y1, detections[i].x2, detections[i].y2)
        for j in range(i + 1, n):
            b = (detections[j].x1, detections[j].y1, detections[j].x2, detections[j].y2)
            iou = compute_iou(a, b)
            ios = _containment(a, b)
            if iou >= 0.40:
                high_iou_040 += 1
            if ios >= 0.75:
                high_ios_075 += 1
            if ios >= 0.85:
                high_ios_085 += 1
    return {
        "pairs_iou_ge_040": high_iou_040,
        "pairs_ios_ge_075": high_ios_075,
        "pairs_ios_ge_085": high_ios_085,
    }


def _load_bgr(rel_path: str) -> np.ndarray:
    prep = PreprocessingService(config=PreprocessingConfig(enable_resize=False))
    res = prep.process_file(BACKEND_DIR / rel_path, mode=ProcessingMode.ORIGINAL)
    return res.original_image


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    diag_dir = OUT_DIR / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    entries = manifest["entries"]

    model_svc = ModelService()
    device, _, _ = model_svc.warmup(DevicePreference.AUTO, imgsz=640)
    # Warm up 960 and 1280 once so timings reflect warm inference.
    model_svc.warmup(DevicePreference.AUTO, imgsz=960)
    model_svc.warmup(DevicePreference.AUTO, imgsz=1280)
    print(f"[baseline] Warmed YOLO11n on device={device}")

    det_svc = DetectionService(model_service=model_svc)
    tile_svc = TiledDetectionService(detection_service=det_svc)
    prof_svc = ProfileDetectionService(detection_service=det_svc, tiling_service=tile_svc)

    # Preload normalized full-resolution originals once.
    images: Dict[str, np.ndarray] = {}
    for e in entries:
        images[e["filename"]] = _load_bgr(e["relative_path"])

    # 1. Strategy comparison across ALL 23 images (conf=0.25, iou=0.45, original pixels)
    strategies = [
        ("global_640", DetectionStrategy.GLOBAL, 640),
        ("global_960", DetectionStrategy.GLOBAL, 960),
        ("global_1280", DetectionStrategy.GLOBAL, 1280),
        ("tiled_640", DetectionStrategy.TILED, 640),
        ("fused_640", DetectionStrategy.FUSED, 640),
    ]
    strategy_rows: List[Dict[str, Any]] = []
    for e in entries:
        fn = e["filename"]
        bgr = images[fn]
        for s_name, strat, imgsz in strategies:
            cfg = DetectionConfig(
                confidence_threshold=0.25,
                iou_threshold=0.45,
                imgsz=imgsz,
                device=DevicePreference.AUTO,
                processing_mode=ProcessingMode.ORIGINAL,
            )
            res = tile_svc.detect(bgr, config=cfg, strategy=strat, annotate=(fn in ("classroom_01.jpg", "classroom_02.jpg", "classroom_04.webp", "classroom_13.jpg", "classroom_14.jpg") and s_name in ("global_640", "global_960", "fused_640")))
            m = res.output.metadata
            ov = _analyze_remaining_overlaps(m.detections)
            strategy_rows.append(
                {
                    "filename": fn,
                    "split": e["split"],
                    "group": e["group"],
                    "width": e["width"],
                    "height": e["height"],
                    "verification_status": e["verification_status"],
                    "actual_count": e["actual_count"],
                    "strategy": s_name,
                    "imgsz": imgsz,
                    "tiles_processed": m.tiles_processed,
                    "raw_global": res.diagnostics.raw_global_count,
                    "raw_tile": res.diagnostics.raw_tile_count,
                    "pre_fusion": m.pre_fusion_count,
                    "suppressed": m.suppressed_duplicates_count,
                    "final_count": m.total_chairs,
                    "mean_conf": m.mean_confidence,
                    "min_conf": m.min_confidence,
                    "max_conf": m.max_confidence,
                    "inf_ms": round(m.inference_time_ms, 2),
                    "fusion_ms": round(res.diagnostics.fusion_time_ms, 3),
                    "total_ms": round(m.total_processing_time_ms or 0.0, 2),
                    "device": m.inference_device,
                    **ov,
                }
            )
            if fn in ("classroom_01.jpg", "classroom_02.jpg", "classroom_04.webp", "classroom_13.jpg") and s_name == "fused_640":
                cv2.imwrite(str(diag_dir / f"{Path(fn).stem}_fused_640_baseline_ann.jpg"), res.output.annotated_image)
                if res.diagnostics.tiles:
                    cv2.imwrite(
                        str(diag_dir / f"{Path(fn).stem}_fused_640_baseline_fusion.jpg"),
                        draw_fusion_diagnostic(bgr, m.detections, res.diagnostics.suppressed_boxes),
                    )
                    cv2.imwrite(
                        str(diag_dir / f"{Path(fn).stem}_fused_640_baseline_tiles.jpg"),
                        draw_tile_grid_diagnostic(bgr, res.diagnostics.tiles, m.detections),
                    )

    # 2. Current AUTO profile behavior across ALL 23 images (conf=0.25, iou=0.45)
    auto_rows: List[Dict[str, Any]] = []
    for e in entries:
        fn = e["filename"]
        res = prof_svc.detect_with_profile(
            images[fn],
            profile=DetectionProfile.AUTO,
            confidence_threshold=0.25,
            iou_threshold=0.45,
            device=DevicePreference.AUTO,
            processing_mode=ProcessingMode.ORIGINAL,
            annotate=False,
        )
        m = res.output.metadata
        auto_rows.append(
            {
                "filename": fn,
                "split": e["split"],
                "dim": f"{e['width']}x{e['height']}",
                "lum": e["mean_luminance"],
                "selected_strategy": res.selected_strategy.value,
                "actual_imgsz": res.actual_imgsz,
                "tiles_processed": res.tiles_processed,
                "final_count": m.total_chairs,
                "mean_conf": m.mean_confidence,
                "reason": res.selection_reason,
                "total_ms": round(res.total_processing_time_ms, 2),
            }
        )

    # 3. Calibration-only confidence sweep (0.15..0.35, iou=0.45) on global_640, global_960, fused_640
    cal_entries = [e for e in entries if e["split"] == "calibration"]
    conf_sweep_rows: List[Dict[str, Any]] = []
    for strat_name, strat, imgsz in [("global_640", DetectionStrategy.GLOBAL, 640), ("global_960", DetectionStrategy.GLOBAL, 960), ("fused_640", DetectionStrategy.FUSED, 640)]:
        for conf in (0.15, 0.20, 0.25, 0.30, 0.35):
            total_chairs = 0
            neg_fps = 0
            total_sup = 0
            total_ios75 = 0
            for e in cal_entries:
                cfg = DetectionConfig(confidence_threshold=conf, iou_threshold=0.45, imgsz=imgsz, device=DevicePreference.AUTO, processing_mode=ProcessingMode.ORIGINAL)
                res = tile_svc.detect(images[e["filename"]], config=cfg, strategy=strat, annotate=False)
                m = res.output.metadata
                total_chairs += m.total_chairs
                if e["group"] == "negative":
                    neg_fps += m.total_chairs
                total_sup += m.suppressed_duplicates_count or 0
                total_ios75 += _analyze_remaining_overlaps(m.detections)["pairs_ios_ge_075"]
            conf_sweep_rows.append(
                {
                    "strategy": strat_name,
                    "confidence": conf,
                    "iou": 0.45,
                    "cal_total_pred": total_chairs,
                    "cal_neg_fp": neg_fps,
                    "cal_suppressed": total_sup,
                    "cal_surviving_ios75": total_ios75,
                }
            )

    # 4. Calibration-only NMS IoU sweep (0.35..0.60, conf=0.25) on global_960 and fused_640
    iou_sweep_rows: List[Dict[str, Any]] = []
    for strat_name, strat, imgsz in [("global_960", DetectionStrategy.GLOBAL, 960), ("fused_640", DetectionStrategy.FUSED, 640)]:
        for iou in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
            total_chairs = 0
            neg_fps = 0
            total_ios75 = 0
            for e in cal_entries:
                cfg = DetectionConfig(confidence_threshold=0.25, iou_threshold=iou, imgsz=imgsz, device=DevicePreference.AUTO, processing_mode=ProcessingMode.ORIGINAL)
                res = tile_svc.detect(images[e["filename"]], config=cfg, strategy=strat, annotate=False)
                m = res.output.metadata
                total_chairs += m.total_chairs
                if e["group"] == "negative":
                    neg_fps += m.total_chairs
                total_ios75 += _analyze_remaining_overlaps(m.detections)["pairs_ios_ge_075"]
            iou_sweep_rows.append(
                {
                    "strategy": strat_name,
                    "confidence": 0.25,
                    "iou": iou,
                    "cal_total_pred": total_chairs,
                    "cal_neg_fp": neg_fps,
                    "cal_surviving_ios75": total_ios75,
                }
            )

    # 5. Same-size DIP mode comparison on ALL 11 calibration images at global_960 (conf=0.25, iou=0.45)
    prep_no_resize = PreprocessingService(config=PreprocessingConfig(enable_resize=False))
    dip_rows: List[Dict[str, Any]] = []
    for e in cal_entries:
        fn = e["filename"]
        bgr = images[fn]
        for mode in (ProcessingMode.ORIGINAL, ProcessingMode.BALANCED, ProcessingMode.LOW_LIGHT, ProcessingMode.ADAPTIVE):
            if mode == ProcessingMode.ORIGINAL:
                inp = bgr
                algs = ["none"]
                dip_ms = 0.0
            else:
                p = prep_no_resize.process_array(bgr, mode=mode)
                inp = p.enhanced_image
                algs = p.metadata.applied_algorithms
                dip_ms = p.metadata.total_processing_time_ms
            cfg = DetectionConfig(confidence_threshold=0.25, iou_threshold=0.45, imgsz=960, device=DevicePreference.AUTO, processing_mode=mode)
            out = det_svc.detect_image(inp, config=cfg, annotate=False)
            m = out.metadata
            dip_rows.append(
                {
                    "filename": fn,
                    "brightness": e["brightness_class"],
                    "lum": e["mean_luminance"],
                    "mode": mode.value,
                    "applied_algs": ",".join(algs),
                    "count": m.total_chairs,
                    "mean_conf": m.mean_confidence,
                    "dip_ms": round(dip_ms, 2),
                    "inf_ms": round(m.inference_time_ms, 2),
                }
            )

    # Aggregate verified count metrics per strategy (strictly verified entries only!)
    verified_summary: Dict[str, Any] = {}
    for s_name, _, _ in strategies:
        rows = [r for r in strategy_rows if r["strategy"] == s_name]
        agg = evaluate_dataset_counts([(r["actual_count"], r["final_count"], r["verification_status"]) for r in rows])
        verified_summary[s_name] = {
            "evaluated_images": agg.evaluated_images,
            "skipped_unverified": agg.skipped_unverified,
            "mae": agg.mae,
            "rmse": agg.rmse,
            "exact_match_rate": agg.exact_match_rate,
            "total_predicted_all_23": sum(r["final_count"] for r in rows),
            "total_neg_fp_5": sum(r["final_count"] for r in rows if r["group"] == "negative"),
            "total_suppressed_all_23": sum(r["suppressed"] or 0 for r in rows),
            "total_surviving_ios75": sum(r["pairs_ios_ge_075"] for r in rows),
            "total_surviving_ios85": sum(r["pairs_ios_ge_085"] for r in rows),
            "total_surviving_iou40": sum(r["pairs_iou_ge_040"] for r in rows),
        }

    payload = {
        "device": device,
        "dataset_note": "Exact mobile test photo (~6 chairs, writing tablets) is NOT present locally; results below use existing 23 downloaded images.",
        "verified_summary": verified_summary,
        "strategy_rows": strategy_rows,
        "auto_profile_rows": auto_rows,
        "conf_sweep_calibration": conf_sweep_rows,
        "iou_sweep_calibration": iou_sweep_rows,
        "dip_mode_comparison_calibration": dip_rows,
    }
    (OUT_DIR / "baseline_experiments.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with (OUT_DIR / "baseline_strategies.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(strategy_rows[0].keys()))
        w.writeheader()
        w.writerows(strategy_rows)

    print("=== BASELINE VERIFIED SUMMARY (6 verified: 1 pos + 5 neg) ===")
    for k, v in verified_summary.items():
        print(f"  {k:12s} | MAE={v['mae']} RMSE={v['rmse']} exact={v['exact_match_rate']} | negFP={v['total_neg_fp_5']} | all23={v['total_predicted_all_23']} | sup={v['total_suppressed_all_23']} | ios>=.75={v['total_surviving_ios75']} iou>=.40={v['total_surviving_iou40']}")

    print("\n=== BASELINE AUTO PROFILE DECISIONS (note >=8 escalation inconsistency!) ===")
    for r in auto_rows:
        if r["final_count"] >= 6 or r["selected_strategy"] != "global" or r["actual_imgsz"] != 640:
            print(f"  {r['filename']:18s} {r['dim']:9s} lum={r['lum']:5.1f} -> {r['selected_strategy']}/{r['actual_imgsz']} cnt={r['final_count']:2d} | {r['reason']}")

    print("\n=== CONFIDENCE SWEEP (CALIBRATION, 11 images) ===")
    for r in conf_sweep_rows:
        print(f"  {r['strategy']:10s} conf={r['confidence']:.2f} | total={r['cal_total_pred']:3d} negFP={r['cal_neg_fp']} sup={r['cal_suppressed']:3d} ios>=.75={r['cal_surviving_ios75']:2d}")

    print("\n=== NMS IOU SWEEP (CALIBRATION, 11 images, conf=0.25) ===")
    for r in iou_sweep_rows:
        print(f"  {r['strategy']:10s} iou={r['iou']:.2f} | total={r['cal_total_pred']:3d} negFP={r['cal_neg_fp']} ios>=.75={r['cal_surviving_ios75']:2d}")


if __name__ == "__main__":
    main()
