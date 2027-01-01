"""Create Phase 4 dataset quality audit, independent ground-truth manifest, and reproducible split.

IMPORTANT:
- Zero YOLO predictions are used as ground truth.
- Images with ambiguous, cropped, distant, ultra-dark, or occluded seating are
  intentionally left ``unverified`` rather than inventing counts.
- No pixel bounding boxes are fabricated.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.utils.image_quality import analyze_image_quality
from app.utils.image_validator import validate_and_decode_file

# Independent visual audit classifications (inspected from original unannotated photos).
AUDIT_CATALOG: Dict[str, Dict[str, Any]] = {
    "classroom_01.jpg": {
        "group": "standard_classroom",
        "chair_design": "tablet_arm_chair",
        "density": "high",
        "lighting": "backlit_windows",
        "occlusion": "high",
        "camera_angle": "elevated_front_side",
        "complexity": "high",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "calibration",
        "notes": "Dense 4032x3024 university room; distant back rows too overlapping for exact unassisted count.",
    },
    "classroom_02.jpg": {
        "group": "standard_classroom",
        "chair_design": "tablet_arm_chair",
        "density": "high",
        "lighting": "balanced_indoor",
        "occlusion": "moderate_high",
        "camera_angle": "rear_view",
        "complexity": "high",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "holdout",
        "notes": "Rear-angle dense rows of tablet-arm chairs; back-row occlusion prevents guaranteed exact count.",
    },
    "classroom_03.jpg": {
        "group": "standard_classroom",
        "chair_design": "plastic_chair_with_separate_desk",
        "density": "high",
        "lighting": "backlit_glare",
        "occlusion": "high",
        "camera_angle": "front_diagonal",
        "complexity": "high",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "holdout",
        "notes": "Dense blue plastic chairs; cropped foreground edges and bright window glare obscure back row.",
    },
    "classroom_04.webp": {
        "group": "standard_classroom",
        "chair_design": "plastic_chair_with_separate_desk",
        "density": "moderate",
        "lighting": "backlit_windows",
        "occlusion": "moderate",
        "camera_angle": "diagonal_wide",
        "complexity": "moderate",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "calibration",
        "notes": "Left-edge cropped chair and back-left AC/window region introduce +/-1-2 ambiguity.",
    },
    "classroom_05.jpg": {
        "group": "challenging_classroom",
        "chair_design": "office_chair",
        "density": "low",
        "lighting": "bright_office",
        "occlusion": "high",
        "camera_angle": "wide_eye_level",
        "complexity": "moderate",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "calibration",
        "notes": "Open office render with curved partitions occluding background chairs; 1 foreground + 1 left clear, additional partially hidden.",
    },
    "classroom_06.jpg": {
        "group": "challenging_classroom",
        "chair_design": "classroom_chair_or_desk",
        "density": "unknown",
        "lighting": "extremely_dark_backlit",
        "occlusion": "severe",
        "camera_angle": "rear_dark",
        "complexity": "extreme",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "calibration",
        "notes": "Ultra-dark JPEG silhouette; chairs indistinguishable from shadow compression blocks.",
    },
    "classroom_07.jpg": {
        "group": "challenging_classroom",
        "chair_design": "wooden_auditorium_or_classroom_chair",
        "density": "high",
        "lighting": "moderate_indoor",
        "occlusion": "moderate",
        "camera_angle": "front_straight",
        "complexity": "high",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "holdout",
        "notes": "Stage/classroom rows with toy/cartoon musicians; bottom edge crops several seats.",
    },
    "classroom_08.jpg": {
        "group": "out_of_scope_seating",
        "chair_design": "fixed_auditorium_seat",
        "density": "high",
        "lighting": "dim_indoor",
        "occlusion": "high",
        "camera_angle": "low_aisle_side",
        "complexity": "high",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "holdout",
        "notes": "Concrete tiered auditorium fixed seating viewed from steep aisle angle.",
    },
    "classroom_10.jpg": {
        "group": "challenging_classroom",
        "chair_design": "upholstered_classroom_chair",
        "density": "moderate",
        "lighting": "dark_backlit",
        "occlusion": "high",
        "camera_angle": "eye_level_diagonal",
        "complexity": "high",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "calibration",
        "notes": "Very dark backlit seminar room; far-left and foreground shadows obscure exact count.",
    },
    "classroom_11.jpg": {
        "group": "out_of_scope_seating",
        "chair_design": "fixed_auditorium_seat",
        "density": "high",
        "lighting": "grayscale_indoor",
        "occlusion": "moderate",
        "camera_angle": "rear_straight",
        "complexity": "high",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "holdout",
        "notes": "B&W photograph of fixed auditorium rows with partial crops on left/right edges.",
    },
    "classroom_12.jpg": {
        "group": "out_of_scope_seating",
        "chair_design": "damaged_auditorium_seat",
        "density": "high",
        "lighting": "overcast_outdoor_or_ruin",
        "occlusion": "severe",
        "camera_angle": "elevated_overhead",
        "complexity": "extreme",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "holdout",
        "notes": "Derelict/damaged theater seating covered in debris; outside normal classroom scope.",
    },
    "classroom_13.jpg": {
        "group": "challenging_classroom",
        "chair_design": "wooden_classroom_chair",
        "density": "moderate",
        "lighting": "bright_outdoor_daylight",
        "occlusion": "moderate_high",
        "camera_angle": "rear_diagonal",
        "complexity": "moderate",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "calibration",
        "notes": "12 clearly distinct chairs plus 1-2 partially occluded behind left-middle cluster; left unverified.",
    },
    "classroom_14.jpg": {
        "group": "standard_classroom",
        "chair_design": "plastic_chair",
        "density": "low",
        "lighting": "indoor_mixed",
        "occlusion": "low",
        "camera_angle": "eye_level_straight",
        "complexity": "low",
        "actual_count": 2,
        "verification_status": "verified",
        "split": "holdout",
        "notes": "Independently verified from unannotated original: exactly 2 yellow plastic chair backs clearly visible behind table (no bboxes fabricated).",
    },
    "classroom_16.jpg": {
        "group": "out_of_scope_seating",
        "chair_design": "fixed_plastic_row_seat",
        "density": "high",
        "lighting": "indoor_mixed",
        "occlusion": "moderate",
        "camera_angle": "elevated_side",
        "complexity": "high",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "calibration",
        "notes": "Red fixed row seats (ferry/transit-style seating), partially cropped on right/bottom.",
    },
    "classroom_17.jpg": {
        "group": "out_of_scope_seating",
        "chair_design": "wooden_reclining_chair",
        "density": "moderate",
        "lighting": "mixed_showroom",
        "occlusion": "high",
        "camera_angle": "diagonal_eye_level",
        "complexity": "high",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "holdout",
        "notes": "Furniture showroom with reclining chairs, cropped foreground left chair, and wrapped chairs in dark rear.",
    },
    "classroom_18.jpg": {
        "group": "challenging_classroom",
        "chair_design": "library_chair",
        "density": "high",
        "lighting": "grayscale_indoor",
        "occlusion": "severe",
        "camera_angle": "wide_elevated",
        "complexity": "extreme",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "calibration",
        "notes": "B&W library reading room with extreme clutter and distant seated person.",
    },
    "classroom_19.jpg": {
        "group": "challenging_classroom",
        "chair_design": "library_chair",
        "density": "moderate",
        "lighting": "grayscale_indoor",
        "occlusion": "severe",
        "camera_angle": "doorway_framed_portrait",
        "complexity": "extreme",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "holdout",
        "notes": "B&W portrait doorway framing a very distant reading room; chairs too small/occluded.",
    },
    "classroom_20.jpg": {
        "group": "challenging_classroom",
        "chair_design": "stacked_folding_chair",
        "density": "high",
        "lighting": "overcast_indoor",
        "occlusion": "severe",
        "camera_angle": "overhead_closeup",
        "complexity": "extreme",
        "actual_count": None,
        "verification_status": "unverified",
        "split": "calibration",
        "notes": "Tightly stacked folding metal chairs viewed overhead; individual seats ambiguous.",
    },
    "negative_01.jpg": {
        "group": "negative",
        "chair_design": "none",
        "density": "zero",
        "lighting": "dim_indoor",
        "occlusion": "none",
        "camera_angle": "eye_level_corridor",
        "complexity": "low",
        "actual_count": 0,
        "verification_status": "verified",
        "split": "calibration",
        "notes": "Empty corridor verified independently: zero visible chairs.",
    },
    "negative_02.jpg": {
        "group": "negative",
        "chair_design": "none",
        "density": "zero",
        "lighting": "indoor_artificial",
        "occlusion": "none",
        "camera_angle": "rotated_closeup",
        "complexity": "moderate",
        "actual_count": 0,
        "verification_status": "verified",
        "split": "holdout",
        "notes": "Hard negative (rotated wire shopping cart grid/aisle) verified independently: zero visible chairs.",
    },
    "negative_03.jpg": {
        "group": "negative",
        "chair_design": "none",
        "density": "zero",
        "lighting": "foggy_outdoor",
        "occlusion": "none",
        "camera_angle": "eye_level_outdoor",
        "complexity": "low",
        "actual_count": 0,
        "verification_status": "verified",
        "split": "calibration",
        "notes": "Outdoor basketball hoop in fog verified independently: zero visible chairs.",
    },
    "negative_04.jpg": {
        "group": "negative",
        "chair_design": "none",
        "density": "zero",
        "lighting": "backlit_archway",
        "occlusion": "none",
        "camera_angle": "eye_level_corridor",
        "complexity": "low",
        "actual_count": 0,
        "verification_status": "verified",
        "split": "holdout",
        "notes": "Brick archway corridor verified independently: zero visible chairs.",
    },
    "negative_05.jpg": {
        "group": "negative",
        "chair_design": "none",
        "density": "zero",
        "lighting": "dim_garage",
        "occlusion": "none",
        "camera_angle": "eye_level_wide",
        "complexity": "moderate",
        "actual_count": 0,
        "verification_status": "verified",
        "split": "holdout",
        "notes": "Hard architectural negative (empty concrete parking garage) verified independently: zero visible chairs.",
    },
}

ANNOTATION_POLICY = {
    "inclusion_rule": "Count only individually identifiable visible chairs with clear structural cues (backrest/seat/legs).",
    "hidden_chairs": "Do not count completely hidden chairs behind desks, pillars, walls, or other chairs.",
    "partial_and_occluded": "Leave image unverified if edge cropping or occlusion creates ambiguity (>0 uncertain chairs).",
    "stacked_chairs": "Tightly stacked folding chairs viewed overhead are marked unverified/challenging.",
    "fixed_auditorium_seats": "Classified under out_of_scope_seating unless clearly separable individual seats.",
    "benches_and_sofas": "Excluded from chair class (not COCO class 56 chair).",
    "model_independence": "All annotations created from unannotated original images without copying YOLO predictions.",
}


def _compute_ahash(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    return (small >= float(small.mean())).flatten()


def _render_audit_sheet(entries: List[Dict[str, Any]], output_path: Path) -> None:
    cols = 4
    tile_w, tile_h, hdr_h = 390, 230, 54
    rows = (len(entries) + cols - 1) // cols
    sheet = np.full((rows * (tile_h + hdr_h), cols * tile_w, 3), 24, dtype=np.uint8)

    for idx, entry in enumerate(entries):
        r, c = idx // cols, idx % cols
        y0, x0 = r * (tile_h + hdr_h), c * tile_w
        img = cv2.imread(str(_BACKEND_DIR / entry["relative_path"]))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        scale = min(tile_w / max(1, iw), tile_h / max(1, ih))
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        res = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        tile = np.full((tile_h, tile_w, 3), 16, dtype=np.uint8)
        ty, tx = (tile_h - nh) // 2, (tile_w - nw) // 2
        tile[ty : ty + nh, tx : tx + nw] = res

        status_color = (46, 204, 113) if entry["verification_status"] == "verified" else (80, 175, 240)
        sheet[y0 : y0 + hdr_h, x0 : x0 + tile_w] = (34, 38, 44)
        cnt_str = str(entry["actual_count"]) if entry["actual_count"] is not None else "?"
        cv2.putText(
            sheet,
            f"{entry['filename']} | GT={cnt_str} ({entry['verification_status'].upper()})",
            (x0 + 8, y0 + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            status_color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            sheet,
            f"split={entry['split']} | {entry['group']} | {entry['width']}x{entry['height']}",
            (x0 + 8, y0 + 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (205, 215, 225),
            1,
            cv2.LINE_AA,
        )
        sheet[y0 + hdr_h : y0 + hdr_h + tile_h, x0 : x0 + tile_w] = tile

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> None:
    eval_dir = _BACKEND_DIR / "test_images" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    sources_by_name: Dict[str, Dict[str, Any]] = {}
    for sub in ("classrooms", "negative"):
        src_path = _BACKEND_DIR / "test_images" / sub / "sources.json"
        if src_path.exists():
            data = json.loads(src_path.read_text(encoding="utf-8"))
            for item in data.get("images", []):
                item["_subdir"] = sub
                sources_by_name[item["filename"]] = item

    entries: List[Dict[str, Any]] = []
    cal_hashes: List[tuple[str, np.ndarray]] = []
    hold_hashes: List[tuple[str, np.ndarray]] = []

    for fname in sorted(AUDIT_CATALOG.keys()):
        if fname not in sources_by_name:
            continue
        meta = sources_by_name[fname]
        audit = AUDIT_CATALOG[fname]
        rel_path = f"test_images/{meta['_subdir']}/{fname}"
        abs_path = _BACKEND_DIR / rel_path
        validated = validate_and_decode_file(abs_path)
        quality = analyze_image_quality(validated.image_bgr)
        sha256 = hashlib.sha256(abs_path.read_bytes()).hexdigest()
        ahash = _compute_ahash(validated.image_bgr)

        if audit["split"] == "calibration":
            cal_hashes.append((fname, ahash))
        else:
            hold_hashes.append((fname, ahash))

        entries.append(
            {
                "filename": fname,
                "relative_path": rel_path,
                "sha256": sha256,
                "width": validated.width,
                "height": validated.height,
                "megapixels": quality.megapixels,
                "mean_luminance": quality.mean_luminance,
                "brightness_class": quality.brightness_class,
                "contrast_std": quality.contrast_std,
                "noise_sigma": quality.noise_sigma,
                "source_website": meta.get("source_website"),
                "source_page_url": meta.get("source_page_url"),
                "license": meta.get("license"),
                "group": audit["group"],
                "chair_design": audit["chair_design"],
                "density": audit["density"],
                "lighting": audit["lighting"],
                "occlusion": audit["occlusion"],
                "camera_angle": audit["camera_angle"],
                "complexity": audit["complexity"],
                "split": audit["split"],
                "actual_count": audit["actual_count"],
                "bounding_boxes": [],
                "verification_status": audit["verification_status"],
                "annotation_provenance": "independent_visual_inspection_unannotated_original",
                "notes": audit["notes"],
            }
        )

    # Verify zero near-duplicates cross calibration <-> holdout split.
    cross_near_dups: List[Dict[str, Any]] = []
    for cf, ch in cal_hashes:
        for hf, hh in hold_hashes:
            dist = int(np.count_nonzero(ch != hh))
            if dist <= 5:
                cross_near_dups.append({"calibration": cf, "holdout": hf, "hamming_distance": dist})

    verified_count = sum(1 for e in entries if e["verification_status"] == "verified")
    cal_count = sum(1 for e in entries if e["split"] == "calibration")
    hold_count = sum(1 for e in entries if e["split"] == "holdout")

    payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split_method": "deterministic_stratified_manual_catalog",
        "matching_iou_threshold": 0.50,
        "annotation_policy": ANNOTATION_POLICY,
        "summary": {
            "total_images": len(entries),
            "verified_images": verified_count,
            "verified_positive_images": sum(
                1 for e in entries if e["verification_status"] == "verified" and (e["actual_count"] or 0) > 0
            ),
            "verified_negative_images": sum(
                1 for e in entries if e["verification_status"] == "verified" and e["actual_count"] == 0
            ),
            "unverified_images": len(entries) - verified_count,
            "calibration_images": cal_count,
            "holdout_images": hold_count,
            "cross_split_near_duplicates": cross_near_dups,
            "recommendation_status": (
                "preliminary_provisional" if verified_count < 15 else "calibrated"
            ),
        },
        "entries": entries,
    }

    out_json = eval_dir / "annotations.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Also update negative ground_truth.json to reflect verified zeros cleanly.
    neg_gt_path = _BACKEND_DIR / "test_images" / "negative" / "ground_truth.json"
    if neg_gt_path.exists():
        neg_gt = json.loads(neg_gt_path.read_text(encoding="utf-8"))
        for item in neg_gt.get("entries", []):
            if item["filename"] in AUDIT_CATALOG:
                item["actual_count"] = 0
                item["verification_status"] = "verified"
                item["notes"] = AUDIT_CATALOG[item["filename"]]["notes"]
        neg_gt_path.write_text(json.dumps(neg_gt, indent=2), encoding="utf-8")

    # Also update classroom_14 in classrooms/ground_truth.json
    cls_gt_path = _BACKEND_DIR / "test_images" / "classrooms" / "ground_truth.json"
    if cls_gt_path.exists():
        cls_gt = json.loads(cls_gt_path.read_text(encoding="utf-8"))
        for item in cls_gt.get("entries", []):
            if item["filename"] == "classroom_14.jpg":
                item["actual_count"] = 2
                item["verification_status"] = "verified"
                item["notes"] = AUDIT_CATALOG["classroom_14.jpg"]["notes"]
        cls_gt_path.write_text(json.dumps(cls_gt, indent=2), encoding="utf-8")

    sheet_path = _BACKEND_DIR / "results" / "phase4" / "ground_truth_contact_sheet.jpg"
    _render_audit_sheet(entries, sheet_path)

    print(json.dumps(payload["summary"], indent=2))
    print(f"Wrote {out_json}")
    print(f"Wrote {sheet_path}")


if __name__ == "__main__":
    main()
