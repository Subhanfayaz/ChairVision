"""Phase 7B post-refinement verification, MPS/CPU benchmark, and diagnostic visuals.

Compares refined pipeline against saved baseline_experiments.json:
- All 23 images across FAST, BALANCED, HIGH_ACCURACY (FUSED), AUTO
- Calibration (11) vs Holdout (12) evaluated separately
- MPS vs CPU latency + RSS memory benchmark on small / high-res / dense / negative images
- Before-vs-after fused diagnostic visualizations and contact sheet under backend/results/phase7b/
"""

from __future__ import annotations

import csv
import json
import resource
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
from app.utils.bounding_boxes import compute_iou, compute_ios
from app.utils.evaluation import evaluate_dataset_counts
from app.utils.visualization import (
    build_side_by_side_comparison,
    draw_fusion_diagnostic,
    draw_tile_grid_diagnostic,
)

ANNOTATIONS_PATH = BACKEND_DIR / "test_images" / "evaluation" / "annotations.json"
BASELINE_PATH = BACKEND_DIR / "results" / "phase7b" / "baseline" / "baseline_experiments.json"
OUT_DIR = BACKEND_DIR / "results" / "phase7b" / "refined"


def _rss_mb() -> float:
    """Current peak RSS in MB (macOS ru_maxrss is bytes)."""
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(val / (1024.0 * 1024.0), 1)
    return round(val / 1024.0, 1)


def _overlap_pairs(dets) -> tuple[int, int]:
    iou40 = ios85 = 0
    n = len(dets)
    for i in range(n):
        a = (dets[i].x1, dets[i].y1, dets[i].x2, dets[i].y2)
        for j in range(i + 1, n):
            b = (dets[j].x1, dets[j].y1, dets[j].x2, dets[j].y2)
            if compute_iou(a, b) >= 0.40:
                iou40 += 1
            if compute_ios(a, b) >= 0.85:
                ios85 += 1
    return iou40, ios85


def _build_contact_sheet(images: List[tuple[str, np.ndarray]], cols: int = 2) -> np.ndarray:
    if not images:
        return np.zeros((100, 100, 3), dtype=np.uint8)
    cell_w, cell_h = 640, 420
    rows = (len(images) + cols - 1) // cols
    sheet = np.full((rows * cell_h, cols * cell_w, 3), 24, dtype=np.uint8)
    for idx, (label, img) in enumerate(images):
        r, c = divmod(idx, cols)
        h, w = img.shape[:2]
        scale = min((cell_w - 16) / max(w, 1), (cell_h - 40) / max(h, 1))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        x0 = c * cell_w + (cell_w - nw) // 2
        y0 = r * cell_h + 30 + (cell_h - 38 - nh) // 2
        sheet[y0 : y0 + nh, x0 : x0 + nw] = resized
        cv2.putText(sheet, label, (c * cell_w + 10, r * cell_h + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 245, 240), 1, cv2.LINE_AA)
    return sheet


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    diag_dir = OUT_DIR / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    entries = manifest["entries"]
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))

    prep = PreprocessingService(config=PreprocessingConfig(enable_resize=False))
    images = {
        e["filename"]: prep.process_file(BACKEND_DIR / e["relative_path"], mode=ProcessingMode.ORIGINAL).original_image
        for e in entries
    }

    model_svc = ModelService()
    active_dev, _, _ = model_svc.warmup(DevicePreference.AUTO, imgsz=640)
    model_svc.warmup(DevicePreference.AUTO, imgsz=960)
    model_svc.warmup(DevicePreference.AUTO, imgsz=1280)
    det_svc = DetectionService(model_service=model_svc)
    tile_svc = TiledDetectionService(detection_service=det_svc)
    prof_svc = ProfileDetectionService(detection_service=det_svc, tiling_service=tile_svc)

    # 1. Refined FUSED @ conf=0.25 and conf=0.15 across all 23 images
    fused_rows: List[Dict[str, Any]] = []
    sheet_items: List[tuple[str, np.ndarray]] = []
    for conf in (0.25, 0.15):
        for e in entries:
            fn = e["filename"]
            bgr = images[fn]
            cfg = DetectionConfig(confidence_threshold=conf, iou_threshold=0.45, imgsz=640, device=DevicePreference.AUTO, processing_mode=ProcessingMode.ORIGINAL)
            do_vis = conf == 0.25 and fn in ("classroom_01.jpg", "classroom_02.jpg", "classroom_04.webp", "classroom_13.jpg")
            res = tile_svc.detect(bgr, config=cfg, strategy=DetectionStrategy.FUSED, annotate=do_vis)
            m = res.output.metadata
            i40, i85 = _overlap_pairs(m.detections)
            fused_rows.append(
                {
                    "filename": fn,
                    "split": e["split"],
                    "group": e["group"],
                    "verification_status": e["verification_status"],
                    "actual_count": e["actual_count"],
                    "conf": conf,
                    "tiles_processed": m.tiles_processed,
                    "raw_global": res.diagnostics.raw_global_count,
                    "raw_tile": res.diagnostics.raw_tile_count,
                    "pre_fusion": m.pre_fusion_count,
                    "suppressed": m.suppressed_duplicates_count,
                    "final_count": m.total_chairs,
                    "mean_conf": m.mean_confidence,
                    "inf_ms": round(m.inference_time_ms, 2),
                    "fusion_ms": round(res.diagnostics.fusion_time_ms, 3),
                    "total_ms": round(m.total_processing_time_ms or 0.0, 2),
                    "iou40": i40,
                    "ios85": i85,
                }
            )
            if do_vis:
                stem = Path(fn).stem
                fusion_img = draw_fusion_diagnostic(bgr, m.detections, res.diagnostics.suppressed_boxes)
                tiles_img = draw_tile_grid_diagnostic(bgr, res.diagnostics.tiles, m.detections)
                cv2.imwrite(str(diag_dir / f"{stem}_fused_refined_ann.jpg"), res.output.annotated_image)
                cv2.imwrite(str(diag_dir / f"{stem}_fused_refined_fusion.jpg"), fusion_img)
                cv2.imwrite(str(diag_dir / f"{stem}_fused_refined_tiles.jpg"), tiles_img)
                base_fusion_path = BACKEND_DIR / "results" / "phase7b" / "baseline" / "diagnostics" / f"{stem}_fused_640_baseline_fusion.jpg"
                if base_fusion_path.exists():
                    base_img = cv2.imread(str(base_fusion_path))
                    if base_img is not None:
                        sbs = build_side_by_side_comparison(
                            base_img,
                            fusion_img,
                            summary_text=f"{fn} | FUSED conf=0.25 | Baseline vs Phase 7B Refined (kept={m.total_chairs}, sup={m.suppressed_duplicates_count})",
                        )
                        cv2.imwrite(str(diag_dir / f"{stem}_before_after_fusion.jpg"), sbs)
                sheet_items.append((f"{fn} | FUSED kept={m.total_chairs} sup={m.suppressed_duplicates_count}", fusion_img))

    if sheet_items:
        cv2.imwrite(str(OUT_DIR / "refined_contact_sheet.jpg"), _build_contact_sheet(sheet_items))

    # 2. Refined AUTO profile across all 23 images (conf=0.25)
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
            annotate=True,
        )
        m = res.output.metadata
        auto_rows.append(
            {
                "filename": fn,
                "split": e["split"],
                "group": e["group"],
                "verification_status": e["verification_status"],
                "actual_count": e["actual_count"],
                "dim": f"{e['width']}x{e['height']}",
                "selected_strategy": res.selected_strategy.value,
                "actual_imgsz": res.actual_imgsz,
                "tiles_processed": res.tiles_processed,
                "final_count": m.total_chairs,
                "mean_conf": m.mean_confidence,
                "total_ms": round(res.total_processing_time_ms, 2),
                "reason": res.selection_reason,
            }
        )

    # 3. MPS vs CPU benchmark on 4 representative images (small, high-res/dense, overlapping, negative)
    bench_targets = [
        ("small_moderate", "classroom_04.webp"),
        ("highres_dense", "classroom_01.jpg"),
        ("overlapping", "classroom_13.jpg"),
        ("negative", "negative_01.jpg"),
    ]
    bench_rows: List[Dict[str, Any]] = []
    for dev in (DevicePreference.MPS, DevicePreference.CPU):
        if dev == DevicePreference.MPS and not ModelService.mps_available():
            continue
        model_svc.warmup(dev, imgsz=640)
        model_svc.warmup(dev, imgsz=960)
        for label, fn in bench_targets:
            bgr = images[fn]
            for prof in (DetectionProfile.FAST, DetectionProfile.BALANCED, DetectionProfile.AUTO, DetectionProfile.HIGH_ACCURACY):
                t0 = time.perf_counter()
                res = prof_svc.detect_with_profile(
                    bgr,
                    profile=prof,
                    confidence_threshold=0.25,
                    iou_threshold=0.45,
                    device=dev,
                    processing_mode=ProcessingMode.ORIGINAL,
                    annotate=False,
                )
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                m = res.output.metadata
                bench_rows.append(
                    {
                        "device": m.inference_device,
                        "scene": label,
                        "filename": fn,
                        "profile": prof.value,
                        "strategy": res.selected_strategy.value,
                        "imgsz": res.actual_imgsz,
                        "tiles": res.tiles_processed,
                        "raw_pre_fusion": m.pre_fusion_count,
                        "suppressed": m.suppressed_duplicates_count,
                        "final_count": m.total_chairs,
                        "inf_ms": round(m.inference_time_ms, 2),
                        "fusion_ms": round(res.diagnostics.fusion_time_ms, 3) if res.diagnostics else 0.0,
                        "total_ms": wall_ms,
                        "peak_rss_mb": _rss_mb(),
                    }
                )

    # 4. Separate verified Calibration vs Holdout summaries
    def _agg(rows):
        return evaluate_dataset_counts([(r["actual_count"], r["final_count"], r["verification_status"]) for r in rows]).__dict__

    fused_025 = [r for r in fused_rows if r["conf"] == 0.25]
    fused_015 = [r for r in fused_rows if r["conf"] == 0.15]

    summary = {
        "active_device": active_dev,
        "fused_025_all_verified": _agg(fused_025),
        "fused_025_cal_verified": _agg([r for r in fused_025 if r["split"] == "calibration"]),
        "fused_025_hold_verified": _agg([r for r in fused_025 if r["split"] == "holdout"]),
        "fused_015_all_verified": _agg(fused_015),
        "auto_all_verified": _agg(auto_rows),
        "auto_cal_verified": _agg([r for r in auto_rows if r["split"] == "calibration"]),
        "auto_hold_verified": _agg([r for r in auto_rows if r["split"] == "holdout"]),
        "fused_025_stats": {
            "total_all23": sum(r["final_count"] for r in fused_025),
            "neg_fp_5": sum(r["final_count"] for r in fused_025 if r["group"] == "negative"),
            "suppressed_total": sum(r["suppressed"] or 0 for r in fused_025),
            "surviving_iou40": sum(r["iou40"] for r in fused_025),
            "surviving_ios85": sum(r["ios85"] for r in fused_025),
        },
        "fused_015_stats": {
            "total_all23": sum(r["final_count"] for r in fused_015),
            "neg_fp_5": sum(r["final_count"] for r in fused_015 if r["group"] == "negative"),
            "suppressed_total": sum(r["suppressed"] or 0 for r in fused_015),
            "surviving_iou40": sum(r["iou40"] for r in fused_015),
            "surviving_ios85": sum(r["ios85"] for r in fused_015),
        },
        "baseline_fused_025_verified": baseline["verified_summary"]["fused_640"],
        "peak_rss_mb": _rss_mb(),
    }

    payload = {
        "summary": summary,
        "fused_rows": fused_rows,
        "auto_rows": auto_rows,
        "benchmark_mps_cpu": bench_rows,
    }
    (OUT_DIR / "refined_verification.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (OUT_DIR / "benchmark_mps_cpu.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bench_rows[0].keys()))
        w.writeheader()
        w.writerows(bench_rows)

    print("=== REFINED VERIFIED SUMMARY ===")
    print("  FUSED conf=0.25 ALL:", summary["fused_025_all_verified"])
    print("  FUSED conf=0.25 CAL:", summary["fused_025_cal_verified"])
    print("  FUSED conf=0.25 HOLD:", summary["fused_025_hold_verified"])
    print("  FUSED conf=0.25 stats:", summary["fused_025_stats"])
    print("  FUSED conf=0.15 ALL:", summary["fused_015_all_verified"])
    print("  FUSED conf=0.15 stats:", summary["fused_015_stats"])
    print("  AUTO ALL:", summary["auto_all_verified"])
    print("  AUTO CAL:", summary["auto_cal_verified"])
    print("  AUTO HOLD:", summary["auto_hold_verified"])

    print("\n=== REFINED AUTO PROFILE DECISIONS (compare classroom_03 & 04!) ===")
    for r in auto_rows:
        if r["final_count"] >= 4 or r["selected_strategy"] != "global" or r["actual_imgsz"] != 640:
            print(f"  {r['filename']:18s} {r['dim']:9s} -> {r['selected_strategy']}/{r['actual_imgsz']} cnt={r['final_count']:2d} {r['total_ms']:6.1f}ms | {r['reason']}")

    print("\n=== MPS vs CPU BENCHMARK ===")
    for r in bench_rows:
        print(f"  {r['device']:3s} {r['scene']:14s} {r['profile']:13s} -> {r['strategy']:6s}/{r['imgsz']:4d} t={r['tiles']:2d} cnt={r['final_count']:2d} sup={str(r['suppressed']):4s} inf={r['inf_ms']:6.1f}ms tot={r['total_ms']:6.1f}ms rss={r['peak_rss_mb']}MB")


if __name__ == "__main__":
    main()
