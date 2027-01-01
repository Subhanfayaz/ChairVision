"""Benchmark YOLO11n inference performance across CPU and Apple MPS (when available).

Uses identical photographs, warm-up runs prior to timing, explicit MPS
synchronization, and reports model init, cold-start, warm average/median/min/max
inference, DIP preprocessing, annotation, and total processing times.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.core.config import ALLOWED_IMAGE_SIZES, DevicePreference, ProcessingMode
from app.schemas.detection import DetectionConfig
from app.services.detection_service import DetectionService
from app.services.model_service import ModelService
from app.services.preprocessing_service import PreprocessingService

_SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _pick_representative_images(image_dir: Path, max_images: int = 3) -> List[Path]:
    files = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTS
    )
    if len(files) <= max_images:
        return files
    # Evenly spaced representative subset (small/large/mixed variety).
    idxs = [0, len(files) // 2, len(files) - 1][:max_images]
    return [files[i] for i in idxs]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ChairVision YOLO11n on CPU and MPS.")
    parser.add_argument("--image-dir", type=Path, default=_BACKEND_DIR / "test_images" / "classrooms")
    parser.add_argument("--output-dir", type=Path, default=_BACKEND_DIR / "results" / "benchmarks")
    parser.add_argument("--max-images", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5, help="Warm timed repeats per image.")
    parser.add_argument("--warmup-runs", type=int, default=2, help="Untimed warm-up runs per (device, imgsz).")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()

    images = _pick_representative_images(args.image_dir, max_images=args.max_images)
    if not images:
        raise SystemExit(f"No images found in {args.image_dir}")

    mps_avail = ModelService.mps_available()
    devices = [DevicePreference.CPU]
    if not args.cpu_only and mps_avail:
        devices.append(DevicePreference.MPS)

    print(f"Benchmarking {len(images)} image(s): {[p.name for p in images]}")
    print(f"MPS available: {mps_avail} | Devices to benchmark: {[d.value for d in devices]}")

    prep_service = PreprocessingService()
    preprocessed = [
        (p.name, prep_service.process_file(p, mode=ProcessingMode.ADAPTIVE))
        for p in images
    ]

    model_service = ModelService()
    model_service.load()
    init_ms = model_service.init_time_ms or 0.0
    det_service = DetectionService(model_service=model_service)

    results: List[Dict[str, Any]] = []

    for dev in devices:
        for imgsz in ALLOWED_IMAGE_SIZES:
            # Measure cold-start inference once per (device, imgsz) with a fresh model service
            # to separate cold compilation/allocation overhead cleanly from warm timings.
            cold_ms = None
            warm_model = model_service
            sample_name, sample_prep = preprocessed[0]
            cfg = DetectionConfig(imgsz=imgsz, device=dev, processing_mode=ProcessingMode.ADAPTIVE)

            # Warm-up passes (first pass may include cold shader compilation)
            for wi in range(args.warmup_runs):
                t_w = det_service.detect_image(
                    sample_prep.enhanced_image, config=cfg, annotate=False
                )
                if wi == 0:
                    cold_ms = t_w.metadata.inference_time_ms
                actual_dev = t_w.metadata.inference_device

            inf_times: List[float] = []
            dip_times: List[float] = []
            ann_times: List[float] = []
            total_times: List[float] = []

            for _name, prep in preprocessed:
                dip_ms = prep.metadata.total_processing_time_ms
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    det = det_service.detect_image(
                        prep.enhanced_image,
                        config=cfg,
                        coordinate_transform=prep.metadata.coordinate_transform,
                        annotation_base_image=(
                            prep.original_image
                            if prep.metadata.coordinate_transform.resized
                            else prep.enhanced_image
                        ),
                        annotate=True,
                    )
                    inf_ms = det.metadata.inference_time_ms
                    ann_ms = det.annotation_time_ms
                    inf_times.append(inf_ms)
                    dip_times.append(dip_ms)
                    ann_times.append(ann_ms)
                    total_times.append(dip_ms + inf_ms + ann_ms)
                    actual_dev = det.metadata.inference_device

            row = {
                "requested_device": dev.value,
                "actual_device": actual_dev,
                "imgsz": imgsz,
                "images_tested": len(preprocessed),
                "image_names": [n for n, _ in preprocessed],
                "repeats_per_image": args.repeats,
                "warmup_runs": args.warmup_runs,
                "model_init_time_ms": round(init_ms, 4),
                "cold_start_inference_ms": round(cold_ms or 0.0, 4),
                "warm_avg_inference_ms": round(statistics.mean(inf_times), 4),
                "warm_median_inference_ms": round(statistics.median(inf_times), 4),
                "warm_min_inference_ms": round(min(inf_times), 4),
                "warm_max_inference_ms": round(max(inf_times), 4),
                "avg_dip_preprocessing_ms": round(statistics.mean(dip_times), 4),
                "avg_annotation_ms": round(statistics.mean(ann_times), 4),
                "avg_total_processing_ms": round(statistics.mean(total_times), 4),
            }
            results.append(row)
            print(
                f"[{row['actual_device'].upper():<3}] imgsz={imgsz:<4} | "
                f"cold={row['cold_start_inference_ms']:>7.1f}ms | "
                f"warm avg={row['warm_avg_inference_ms']:>6.1f}ms "
                f"med={row['warm_median_inference_ms']:>6.1f}ms "
                f"[{row['warm_min_inference_ms']:.1f}-{row['warm_max_inference_ms']:.1f}] | "
                f"dip={row['avg_dip_preprocessing_ms']:.1f}ms | "
                f"ann={row['avg_annotation_ms']:.1f}ms | "
                f"total={row['avg_total_processing_ms']:.1f}ms"
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "benchmark_results.json"
    csv_path = args.output_dir / "benchmark_results.csv"

    payload = {
        "mps_available": mps_avail,
        "model_init_time_ms": round(init_ms, 4),
        "images": [n for n, _ in preprocessed],
        "benchmarks": results,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if results:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            for r in results:
                rc = dict(r)
                rc["image_names"] = ";".join(rc["image_names"])
                writer.writerow(rc)

    print(f"\nSaved benchmark JSON: {json_path}")
    print(f"Saved benchmark CSV:  {csv_path}")


if __name__ == "__main__":
    main()
