"""Command-line chair detection and Original vs. DIP-Enhanced comparison tool.

Examples:
    cd backend
    .venv/bin/python scripts/test_detection.py \\
      --image test_images/classrooms/classroom_01.jpg \\
      --mode adaptive --confidence 0.25 --iou 0.45 --imgsz 640 --device auto --compare

    .venv/bin/python scripts/test_detection.py \\
      --batch-dir test_images/classrooms --mode adaptive --compare
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.core.config import ALLOWED_IMAGE_SIZES, DevicePreference, ProcessingMode
from app.core.exceptions import ChairVisionError
from app.schemas.detection import DetectionConfig
from app.services.comparison_service import ComparisonService
from app.services.detection_service import DetectionService
from app.services.model_service import ModelService
from app.services.preprocessing_service import PreprocessingService
from app.utils.evaluation import evaluate_count

_SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _load_manifest_map(directory: Path) -> Dict[str, Dict[str, Any]]:
    meta: Dict[str, Dict[str, Any]] = {}
    sources_file = directory / "sources.json"
    if sources_file.exists():
        try:
            payload = json.loads(sources_file.read_text(encoding="utf-8"))
            for item in payload.get("images", []):
                meta[item["filename"]] = dict(item)
        except Exception:
            pass
    gt_file = directory / "ground_truth.json"
    if gt_file.exists():
        try:
            gt_payload = json.loads(gt_file.read_text(encoding="utf-8"))
            for entry in gt_payload.get("entries", []):
                fname = entry["filename"]
                meta.setdefault(fname, {})
                meta[fname]["ground_truth_status"] = entry.get("verification_status", "unverified")
                meta[fname]["ground_truth_count"] = entry.get("actual_count")
        except Exception:
            pass
    return meta


def _build_contact_sheet(
    items: List[Tuple[str, Path, str]],
    output_path: Path,
    cols: int = 4,
    tile_w: int = 460,
    tile_h: int = 310,
) -> Optional[Path]:
    if not items:
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header_h = 34
    rows = (len(items) + cols - 1) // cols
    sheet = np.full((rows * (tile_h + header_h), cols * tile_w, 3), 24, dtype=np.uint8)

    for idx, (label, path, sublabel) in enumerate(items):
        img = cv2.imread(str(path))
        if img is None:
            continue
        r, c = idx // cols, idx % cols
        y0, x0 = r * (tile_h + header_h), c * tile_w

        ih, iw = img.shape[:2]
        scale = min(tile_w / max(1, iw), tile_h / max(1, ih))
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

        tile = np.full((tile_h, tile_w, 3), 18, dtype=np.uint8)
        ty = (tile_h - nh) // 2
        tx = (tile_w - nw) // 2
        tile[ty : ty + nh, tx : tx + nw] = resized

        sheet[y0 : y0 + header_h, x0 : x0 + tile_w] = (36, 40, 46)
        cv2.putText(sheet, f"{label} | {sublabel}", (x0 + 8, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 245, 245), 1, cv2.LINE_AA)
        sheet[y0 + header_h : y0 + header_h + tile_h, x0 : x0 + tile_w] = tile

    cv2.imwrite(str(output_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return output_path


def _write_csv(rows: List[Dict[str, Any]], csv_path: Path) -> None:
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image",
        "status",
        "scene_category",
        "dimensions",
        "enhanced_dimensions",
        "preprocessing_resized",
        "processing_mode",
        "original_count",
        "enhanced_count",
        "count_difference",
        "original_mean_confidence",
        "enhanced_mean_confidence",
        "mean_confidence_difference",
        "dip_preprocessing_time_ms",
        "original_inference_time_ms",
        "enhanced_inference_time_ms",
        "annotation_time_ms",
        "total_processing_time_ms",
        "inference_device",
        "applied_algorithms",
        "ground_truth_status",
        "ground_truth_count",
        "warnings",
        "error",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat = dict(row)
            if isinstance(flat.get("applied_algorithms"), list):
                flat["applied_algorithms"] = ";".join(flat["applied_algorithms"])
            if isinstance(flat.get("warnings"), list):
                flat["warnings"] = " | ".join(flat["warnings"])
            writer.writerow({k: flat.get(k) for k in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser(description="ChairVision YOLO11n chair detection CLI.")
    parser.add_argument("--image", type=Path, help="Single image path.")
    parser.add_argument("--batch-dir", type=Path, help="Directory of images for batch detection.")
    parser.add_argument("--mode", type=str, default="adaptive", choices=[m.value for m in ProcessingMode])
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640, choices=list(ALLOWED_IMAGE_SIZES))
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--device", type=str, default="auto", choices=[d.value for d in DevicePreference])
    parser.add_argument("--compare", action="store_true", help="Run original vs. DIP-enhanced comparison.")
    parser.add_argument("--same-size", action="store_true", help="Controlled same-size resize for comparison.")
    parser.add_argument("--ground-truth-count", type=int, default=None, help="Optional verified count (single image).")
    parser.add_argument("--output-dir", type=Path, default=_BACKEND_DIR / "results" / "detection")
    parser.add_argument("--contact-sheet", type=Path, default=None, help="Optional path for detection contact sheet.")
    args = parser.parse_args()

    if bool(args.image) == bool(args.batch_dir):
        raise SystemExit("Specify exactly one of --image or --batch-dir.")

    det_cfg = DetectionConfig(
        confidence_threshold=args.confidence,
        iou_threshold=args.iou,
        imgsz=args.imgsz,
        max_det=args.max_det,
        device=DevicePreference(args.device),
        processing_mode=ProcessingMode(args.mode),
    )

    if args.image:
        images = [args.image]
        manifest_map = _load_manifest_map(args.image.parent)
    else:
        assert args.batch_dir is not None
        if not args.batch_dir.is_dir():
            raise SystemExit(f"Directory not found: {args.batch_dir}")
        images = sorted(
            p for p in args.batch_dir.iterdir()
            if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTS
        )
        manifest_map = _load_manifest_map(args.batch_dir)

    if not images:
        raise SystemExit("No supported images found.")

    model_service = ModelService()
    model_service.load()
    warm_device, cold_ms, warm_warn = model_service.warmup(
        device_preference=det_cfg.device, imgsz=det_cfg.imgsz
    )
    print(
        f"Model loaded (init={model_service.init_time_ms:.1f}ms, "
        f"warmed on={warm_device}, cold_warmup={cold_ms:.1f}ms)"
    )
    if warm_warn:
        print(f"  [WARN] {warm_warn}")

    prep_service = PreprocessingService()
    det_service = DetectionService(model_service=model_service)
    comp_service = ComparisonService(preprocessing_service=prep_service, detection_service=det_service)

    summary_rows: List[Dict[str, Any]] = []
    sheet_items: List[Tuple[str, Path, str]] = []
    failures = 0

    for img_path in images:
        meta = manifest_map.get(img_path.name, {})
        scene_cat = meta.get("scene_category", "unknown")
        gt_status = meta.get("ground_truth_status", "unverified")
        gt_count = args.ground_truth_count if args.image else meta.get("ground_truth_count")

        out_dir = args.output_dir / img_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            if args.compare:
                comp = comp_service.compare_file(
                    img_path,
                    detection_config=det_cfg,
                    controlled_same_size=args.same_size,
                )
                m = comp.metadata
                cv2.imwrite(str(out_dir / "original.png"), comp.original_image)
                cv2.imwrite(str(out_dir / "enhanced.png"), comp.enhanced_image)
                cv2.imwrite(str(out_dir / "original_detected.png"), comp.original_annotated)
                cv2.imwrite(str(out_dir / "enhanced_detected.png"), comp.enhanced_annotated)
                cv2.imwrite(str(out_dir / "comparison.png"), comp.comparison_image)

                det_payload = {
                    "original": m.original_detection.model_dump(mode="json"),
                    "enhanced": m.enhanced_detection.model_dump(mode="json"),
                }
                (out_dir / "detections.json").write_text(
                    json.dumps(det_payload, indent=2), encoding="utf-8"
                )
                metrics_payload = m.model_dump(mode="json")
                metrics_payload["ground_truth_status"] = gt_status
                metrics_payload["ground_truth_count"] = gt_count
                if gt_count is not None and (args.image or gt_status == "verified"):
                    metrics_payload["count_evaluation_original"] = evaluate_count(
                        gt_count, m.original_count
                    ).__dict__
                    metrics_payload["count_evaluation_enhanced"] = evaluate_count(
                        gt_count, m.enhanced_count
                    ).__dict__
                (out_dir / "metrics.json").write_text(
                    json.dumps(metrics_payload, indent=2), encoding="utf-8"
                )

                o_conf = f"{m.original_mean_confidence * 100:.1f}%" if m.original_mean_confidence is not None else "n/a"
                e_conf = f"{m.enhanced_mean_confidence * 100:.1f}%" if m.enhanced_mean_confidence is not None else "n/a"
                print(
                    f"[OK] {img_path.name:<20} | orig={m.original_count:>2} ({o_conf}) "
                    f"enh={m.enhanced_count:>2} ({e_conf}) diff={m.count_difference:+d} | "
                    f"dip={m.dip_preprocessing_time_ms:.1f}ms "
                    f"inf=({m.original_inference_time_ms:.1f}/{m.enhanced_inference_time_ms:.1f}ms) | "
                    f"dev={m.enhanced_detection.inference_device} | "
                    f"applied={m.applied_algorithms}"
                )
                summary_rows.append(
                    {
                        "image": img_path.name,
                        "status": "ok",
                        "scene_category": scene_cat,
                        "dimensions": f"{m.original_dimensions.width}x{m.original_dimensions.height}",
                        "enhanced_dimensions": f"{m.enhanced_dimensions.width}x{m.enhanced_dimensions.height}",
                        "preprocessing_resized": m.preprocessing_resized_image,
                        "processing_mode": m.processing_mode.value,
                        "original_count": m.original_count,
                        "enhanced_count": m.enhanced_count,
                        "count_difference": m.count_difference,
                        "original_mean_confidence": m.original_mean_confidence,
                        "enhanced_mean_confidence": m.enhanced_mean_confidence,
                        "mean_confidence_difference": m.mean_confidence_difference,
                        "dip_preprocessing_time_ms": m.dip_preprocessing_time_ms,
                        "original_inference_time_ms": m.original_inference_time_ms,
                        "enhanced_inference_time_ms": m.enhanced_inference_time_ms,
                        "annotation_time_ms": m.annotation_time_ms,
                        "total_processing_time_ms": m.total_processing_time_ms,
                        "inference_device": m.enhanced_detection.inference_device,
                        "applied_algorithms": m.applied_algorithms,
                        "ground_truth_status": gt_status,
                        "ground_truth_count": gt_count,
                        "warnings": m.warnings,
                        "error": None,
                    }
                )
                sheet_items.append(
                    (
                        img_path.stem,
                        out_dir / "enhanced_detected.png",
                        f"O:{m.original_count} E:{m.enhanced_count} ({m.enhanced_detection.inference_device})",
                    )
                )
            else:
                prep = prep_service.process_file(img_path, mode=det_cfg.processing_mode)
                det = det_service.detect_image(
                    prep.enhanced_image,
                    config=det_cfg,
                    coordinate_transform=prep.metadata.coordinate_transform,
                    annotation_base_image=(
                        prep.original_image
                        if prep.metadata.coordinate_transform.resized
                        else prep.enhanced_image
                    ),
                    title_prefix=det_cfg.processing_mode.value.upper(),
                    annotate=True,
                )
                dm = det.metadata
                cv2.imwrite(str(out_dir / "enhanced.png"), prep.enhanced_image)
                cv2.imwrite(str(out_dir / "enhanced_detected.png"), det.annotated_image)
                (out_dir / "detections.json").write_text(
                    json.dumps(det.to_metadata_dict(), indent=2), encoding="utf-8"
                )
                e_conf = f"{dm.mean_confidence * 100:.1f}%" if dm.mean_confidence is not None else "n/a"
                print(
                    f"[OK] {img_path.name:<20} | chairs={dm.total_chairs:>2} ({e_conf}) | "
                    f"inf={dm.inference_time_ms:.1f}ms | dev={dm.inference_device}"
                )
                summary_rows.append(
                    {
                        "image": img_path.name,
                        "status": "ok",
                        "scene_category": scene_cat,
                        "dimensions": f"{prep.metadata.original_dimensions.width}x{prep.metadata.original_dimensions.height}",
                        "enhanced_dimensions": f"{prep.metadata.processed_dimensions.width}x{prep.metadata.processed_dimensions.height}",
                        "preprocessing_resized": prep.metadata.coordinate_transform.resized,
                        "processing_mode": det_cfg.processing_mode.value,
                        "original_count": None,
                        "enhanced_count": dm.total_chairs,
                        "count_difference": None,
                        "original_mean_confidence": None,
                        "enhanced_mean_confidence": dm.mean_confidence,
                        "mean_confidence_difference": None,
                        "dip_preprocessing_time_ms": prep.metadata.total_processing_time_ms,
                        "original_inference_time_ms": None,
                        "enhanced_inference_time_ms": dm.inference_time_ms,
                        "annotation_time_ms": det.annotation_time_ms,
                        "total_processing_time_ms": round(
                            prep.metadata.total_processing_time_ms + dm.inference_time_ms + det.annotation_time_ms, 4
                        ),
                        "inference_device": dm.inference_device,
                        "applied_algorithms": prep.metadata.applied_algorithms,
                        "ground_truth_status": gt_status,
                        "ground_truth_count": gt_count,
                        "warnings": dm.warnings,
                        "error": None,
                    }
                )
                sheet_items.append(
                    (img_path.stem, out_dir / "enhanced_detected.png", f"Count:{dm.total_chairs}")
                )
        except ChairVisionError as exc:
            failures += 1
            print(f"[REJECTED] {img_path.name} -> {exc.code}: {exc.message}")
            summary_rows.append(
                {
                    "image": img_path.name,
                    "status": "rejected",
                    "scene_category": scene_cat,
                    "error": f"{exc.code}: {exc.message}",
                }
            )
        except Exception as exc:
            failures += 1
            print(f"[ERROR] {img_path.name} -> {exc}")
            summary_rows.append(
                {
                    "image": img_path.name,
                    "status": "error",
                    "scene_category": scene_cat,
                    "error": str(exc),
                }
            )

    if args.batch_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "batch_summary.json").write_text(
            json.dumps(summary_rows, indent=2), encoding="utf-8"
        )
        _write_csv(summary_rows, args.output_dir / "batch_summary.csv")
        sheet_target = args.contact_sheet or (args.output_dir / "detection_contact_sheet.jpg")
        sheet_path = _build_contact_sheet(sheet_items, sheet_target)
        print(f"\nSaved summary: {args.output_dir / 'batch_summary.json'}")
        print(f"Saved CSV:     {args.output_dir / 'batch_summary.csv'}")
        if sheet_path:
            print(f"Saved contact sheet: {sheet_path}")

    print(f"Done: {len(summary_rows) - failures} succeeded, {failures} failed/rejected.")


if __name__ == "__main__":
    main()
