"""Staged exploratory calibration for ChairVision YOLO11n detection parameters.

Stages (avoids exhaustive Cartesian explosion on a 16 GB laptop):
1. Confidence threshold sweep: [0.15, 0.25, 0.35, 0.45] at iou=0.45, imgsz=640, adaptive
2. NMS IoU threshold sweep:    [0.40, 0.45, 0.55]       at conf=0.25, imgsz=640, adaptive
3. Resolution sweep:           [640, 960, 1280]         at conf=0.25, iou=0.45, adaptive
4. Processing mode sweep:      [original, balanced, low_light, adaptive] at conf=0.25, iou=0.45, imgsz=640

NOTE: Highest predicted chair count does NOT automatically imply best accuracy.
Do not permanently lock thresholds until independently verified ground-truth
annotations exist.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.core.config import DevicePreference, ProcessingMode
from app.schemas.detection import DetectionConfig
from app.services.detection_service import DetectionService
from app.services.model_service import ModelService
from app.services.preprocessing_service import PreprocessingService

_SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _select_subset(image_dir: Path, max_images: int = 5) -> List[Path]:
    files = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTS
    )
    if len(files) <= max_images:
        return files
    step = (len(files) - 1) / float(max_images - 1)
    idxs = sorted({int(round(i * step)) for i in range(max_images)})
    return [files[i] for i in idxs]


def main() -> None:
    parser = argparse.ArgumentParser(description="Staged exploratory calibration for ChairVision.")
    parser.add_argument("--image-dir", type=Path, default=_BACKEND_DIR / "test_images" / "classrooms")
    parser.add_argument("--output-dir", type=Path, default=_BACKEND_DIR / "results" / "calibration")
    parser.add_argument("--max-images", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto", choices=[d.value for d in DevicePreference])
    args = parser.parse_args()

    subset = _select_subset(args.image_dir, max_images=args.max_images)
    if not subset:
        raise SystemExit(f"No images found in {args.image_dir}")

    print(f"Running staged calibration on {len(subset)} images: {[p.name for p in subset]}")

    model_service = ModelService()
    model_service.load()
    pref = DevicePreference(args.device)
    model_service.warmup(device_preference=pref, imgsz=640)

    prep_service = PreprocessingService()
    det_service = DetectionService(model_service=model_service)

    # Precompute preprocessing results per mode once to avoid redundant work.
    prep_cache: Dict[tuple[str, ProcessingMode], Any] = {}
    for img_path in subset:
        for mode in ProcessingMode:
            prep_cache[(img_path.name, mode)] = prep_service.process_file(img_path, mode=mode)

    experiments: List[tuple[str, DetectionConfig]] = []
    for conf in (0.15, 0.25, 0.35, 0.45):
        experiments.append((
            "confidence_sweep",
            DetectionConfig(confidence_threshold=conf, iou_threshold=0.45, imgsz=640, device=pref, processing_mode=ProcessingMode.ADAPTIVE),
        ))
    for iou in (0.40, 0.45, 0.55):
        experiments.append((
            "iou_sweep",
            DetectionConfig(confidence_threshold=0.25, iou_threshold=iou, imgsz=640, device=pref, processing_mode=ProcessingMode.ADAPTIVE),
        ))
    for imgsz in (640, 960, 1280):
        experiments.append((
            "resolution_sweep",
            DetectionConfig(confidence_threshold=0.25, iou_threshold=0.45, imgsz=imgsz, device=pref, processing_mode=ProcessingMode.ADAPTIVE),
        ))
    for mode in ProcessingMode:
        experiments.append((
            "mode_sweep",
            DetectionConfig(confidence_threshold=0.25, iou_threshold=0.45, imgsz=640, device=pref, processing_mode=mode),
        ))

    rows: List[Dict[str, Any]] = []
    for stage, cfg in experiments:
        for img_path in subset:
            prep = prep_cache[(img_path.name, cfg.processing_mode)]
            det = det_service.detect_image(
                prep.enhanced_image,
                config=cfg,
                coordinate_transform=prep.metadata.coordinate_transform,
                annotate=False,
            )
            dm = det.metadata
            dip_ms = prep.metadata.total_processing_time_ms
            total_ms = round(dip_ms + dm.inference_time_ms, 4)
            rows.append(
                {
                    "stage": stage,
                    "image": img_path.name,
                    "processing_mode": cfg.processing_mode.value,
                    "confidence_threshold": cfg.confidence_threshold,
                    "iou_threshold": cfg.iou_threshold,
                    "imgsz": cfg.imgsz,
                    "device": dm.inference_device,
                    "detected_count": dm.total_chairs,
                    "mean_confidence": dm.mean_confidence,
                    "dip_preprocessing_time_ms": dip_ms,
                    "inference_time_ms": dm.inference_time_ms,
                    "total_processing_time_ms": total_ms,
                    "applied_algorithms": ";".join(prep.metadata.applied_algorithms),
                    "ground_truth_status": "unverified",
                    "notes": "Exploratory count only; do not select highest count as best without verified ground truth.",
                }
            )

    # Print compact stage summaries
    for stage in ("confidence_sweep", "iou_sweep", "resolution_sweep", "mode_sweep"):
        print(f"\n=== {stage.upper()} ===")
        stage_rows = [r for r in rows if r["stage"] == stage]
        grouped: Dict[tuple, List[Dict[str, Any]]] = {}
        for r in stage_rows:
            key = (r["processing_mode"], r["confidence_threshold"], r["iou_threshold"], r["imgsz"])
            grouped.setdefault(key, []).append(r)
        for key, items in grouped.items():
            avg_cnt = sum(i["detected_count"] for i in items) / len(items)
            confs = [i["mean_confidence"] for i in items if i["mean_confidence"] is not None]
            avg_conf = f"{(sum(confs)/len(confs))*100:.1f}%" if confs else "n/a"
            avg_inf = sum(i["inference_time_ms"] for i in items) / len(items)
            avg_tot = sum(i["total_processing_time_ms"] for i in items) / len(items)
            print(
                f"  mode={key[0]:<9} conf={key[1]:.2f} iou={key[2]:.2f} imgsz={key[3]:<4} | "
                f"avg_count={avg_cnt:5.2f} | avg_conf={avg_conf:<6} | "
                f"avg_inf={avg_inf:5.1f}ms | avg_total={avg_tot:5.1f}ms"
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "calibration_results.json"
    csv_path = args.output_dir / "calibration_results.csv"

    json_path.write_text(
        json.dumps(
            {
                "subset_images": [p.name for p in subset],
                "disclaimer": (
                    "Exploratory calibration only. Highest predicted count does NOT "
                    "guarantee best accuracy. Ground-truth verification is required "
                    "before permanently tuning defaults."
                ),
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print(f"\nSaved calibration JSON: {json_path}")
    print(f"Saved calibration CSV:  {csv_path}")


if __name__ == "__main__":
    main()
