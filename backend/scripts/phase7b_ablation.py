"""Phase 7B controlled ablation of fusion, duplicate suppression, and AUTO policies.

Compares on the EXACT SAME cached raw YOLO11n global + tile detections:
1. baseline_greedy       (Phase 4 exact logic)
2. refined_multisignal   (fixed priority + IoU + boundary fragment + cross-source offset dup)
3. refined_unmatched_028 (refined + unmatched tile min_conf=0.28, edge=0.35)
4. refined_unmatched_030 (refined + unmatched tile min_conf=0.30, edge=0.38)
5. refined_unmatched_035 (refined + unmatched tile min_conf=0.35, edge=0.42)
6. soft_nms_gaussian     (Gaussian Soft-NMS, sigma=0.5, score_thr=0.25)
7. wbf_conservative      (Weighted Boxes Fusion, iou_thr=0.50)

Runs across calibration (11) and holdout (12) separately, at conf=0.25 and conf=0.15
(reproducing the exact HIGH_ACCURACY low-conf stress scenario!).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np

from app.core.config import (
    DetectionDefaults,
    DevicePreference,
    PreprocessingConfig,
    ProcessingMode,
)
from app.schemas.detection import DetectionConfig
from app.services.detection_service import DetectionService
from app.services.model_service import ModelService
from app.services.preprocessing_service import PreprocessingService
from app.services.tiling_service import (
    TaggedDetection,
    _touches_internal_tile_edge,
    fuse_and_suppress_duplicates,
    generate_tiles,
)
from app.utils.bounding_boxes import bbox_area, clip_bbox, compute_iou
from app.utils.chair_counter import RawChairDetection
from app.utils.evaluation import evaluate_dataset_counts

ANNOTATIONS_PATH = BACKEND_DIR / "test_images" / "evaluation" / "annotations.json"
OUT_PATH = BACKEND_DIR / "results" / "phase7b" / "ablation_results.json"


def _ios(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    m = min(bbox_area(a), bbox_area(b))
    return inter / m if m > 0.0 else 0.0


def _norm_center_dist(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    acx, acy = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    bcx, bcy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    da = math.hypot(a[2] - a[0], a[3] - a[1])
    db = math.hypot(b[2] - b[0], b[3] - b[1])
    denom = max(math.sqrt(max(da * db, 0.0)), 1.0)
    return math.hypot(acx - bcx, acy - bcy) / denom


def _area_ratio(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    aa, ab = bbox_area(a), bbox_area(b)
    mx = max(aa, ab)
    return min(aa, ab) / mx if mx > 0 else 0.0


def _aspect_sim(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ra = max(a[2] - a[0], 1e-6) / max(a[3] - a[1], 1e-6)
    rb = max(b[2] - b[0], 1e-6) / max(b[3] - b[1], 1e-6)
    return min(ra, rb) / max(ra, rb)


def _priority_key(item: TaggedDetection) -> Tuple[float, float, float, float, float]:
    box = (item.raw.x1, item.raw.y1, item.raw.x2, item.raw.y2)
    eff = float(item.raw.confidence)
    if item.touches_internal_edge:
        eff -= 0.08
    if item.source == "global":
        eff += 0.03
    return (-eff, -bbox_area(box), -float(item.raw.confidence), item.raw.x1, item.raw.y1)


def _run_refined(
    candidates: Sequence[TaggedDetection],
    *,
    unmatched_tile_min_conf: float = 0.0,
    unmatched_edge_min_conf: float = 0.0,
    global_match_iou: float = 0.20,
    dup_iou: float = 0.50,
    contain_thr: float = 0.85,
) -> Tuple[List[RawChairDetection], Dict[str, int]]:
    global_boxes = [
        (c.raw.x1, c.raw.y1, c.raw.x2, c.raw.y2) for c in candidates if c.source == "global"
    ]
    reasons: Dict[str, int] = {}

    # Optional unmatched low-conf tile false-positive guard (only when global pass exists).
    filtered: List[TaggedDetection] = []
    if unmatched_tile_min_conf > 0.0:
        for c in candidates:
            if c.source == "tile":
                cbox = (c.raw.x1, c.raw.y1, c.raw.x2, c.raw.y2)
                has_global_match = any(compute_iou(cbox, g) >= global_match_iou for g in global_boxes)
                if not has_global_match:
                    req = unmatched_edge_min_conf if c.touches_internal_edge else unmatched_tile_min_conf
                    if c.raw.confidence < req:
                        rk = "unmatched_edge_low_conf" if c.touches_internal_edge else "unmatched_tile_low_conf"
                        reasons[rk] = reasons.get(rk, 0) + 1
                        continue
            filtered.append(c)
    else:
        filtered = list(candidates)

    ordered = sorted(filtered, key=_priority_key)
    kept: List[TaggedDetection] = []
    for cand in ordered:
        cbox = (cand.raw.x1, cand.raw.y1, cand.raw.x2, cand.raw.y2)
        carea = bbox_area(cbox)
        sup_reason = None
        for k in kept:
            kbox = (k.raw.x1, k.raw.y1, k.raw.x2, k.raw.y2)
            karea = bbox_area(kbox)
            iou = compute_iou(cbox, kbox)
            if iou >= dup_iou:
                sup_reason = "iou_dup"
                break
            ios = _ios(cbox, kbox)
            if carea < karea * 0.88 and ios >= contain_thr:
                if cand.touches_internal_edge or (
                    cand.source == "tile" and k.raw.confidence - cand.raw.confidence >= 0.05
                ):
                    sup_reason = "boundary_or_tile_fragment"
                    break
            # Cross-source / cross-tile offset duplicate (same scale, similar aspect, very close center)
            same_origin = cand.source == k.source and cand.tile_index == k.tile_index
            if (
                not same_origin
                and iou >= 0.38
                and _area_ratio(cbox, kbox) >= 0.50
                and _aspect_sim(cbox, kbox) >= 0.55
                and _norm_center_dist(cbox, kbox) <= 0.22
            ):
                sup_reason = "cross_source_offset_dup"
                break
        if sup_reason:
            reasons[sup_reason] = reasons.get(sup_reason, 0) + 1
        else:
            kept.append(cand)
    return [k.raw for k in kept], reasons


def _run_soft_nms(candidates: Sequence[TaggedDetection], sigma: float = 0.5, score_thr: float = 0.25) -> List[RawChairDetection]:
    items = [[c.raw, float(c.raw.confidence)] for c in candidates]
    kept: List[RawChairDetection] = []
    while items:
        items.sort(key=lambda x: -x[1])
        best_raw, best_score = items.pop(0)
        if best_score < score_thr:
            break
        kept.append(best_raw)
        bbox = (best_raw.x1, best_raw.y1, best_raw.x2, best_raw.y2)
        next_items = []
        for raw, sc in items:
            iou = compute_iou(bbox, (raw.x1, raw.y1, raw.x2, raw.y2))
            decayed = sc * math.exp(-(iou * iou) / sigma) if iou > 0 else sc
            if decayed >= score_thr:
                next_items.append([raw, decayed])
        items = next_items
    return kept


def _run_wbf(candidates: Sequence[TaggedDetection], iou_thr: float = 0.50, score_thr: float = 0.25) -> List[RawChairDetection]:
    ordered = sorted(candidates, key=lambda c: -float(c.raw.confidence))
    clusters: List[List[TaggedDetection]] = []
    fused_boxes: List[Tuple[float, float, float, float]] = []
    for c in ordered:
        cbox = (c.raw.x1, c.raw.y1, c.raw.x2, c.raw.y2)
        best_idx = -1
        best_iou = 0.0
        for idx, fbox in enumerate(fused_boxes):
            iou = compute_iou(cbox, fbox)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0 and best_iou >= iou_thr:
            clusters[best_idx].append(c)
            cl = clusters[best_idx]
            wsum = sum(x.raw.confidence for x in cl)
            fused_boxes[best_idx] = (
                sum(x.raw.x1 * x.raw.confidence for x in cl) / wsum,
                sum(x.raw.y1 * x.raw.confidence for x in cl) / wsum,
                sum(x.raw.x2 * x.raw.confidence for x in cl) / wsum,
                sum(x.raw.y2 * x.raw.confidence for x in cl) / wsum,
            )
        else:
            clusters.append([c])
            fused_boxes.append(cbox)
    out: List[RawChairDetection] = []
    for cl, fb in zip(clusters, fused_boxes):
        # Conservative score: max confidence (don't artificially dilute unique tile detections!)
        sc = max(x.raw.confidence for x in cl)
        if sc >= score_thr:
            out.append(RawChairDetection(56, "chair", sc, fb[0], fb[1], fb[2], fb[3]))
    return out


def _overlap_stats(dets: Sequence[RawChairDetection]) -> Tuple[int, int]:
    iou40 = 0
    ios85 = 0
    n = len(dets)
    for i in range(n):
        a = (dets[i].x1, dets[i].y1, dets[i].x2, dets[i].y2)
        for j in range(i + 1, n):
            b = (dets[j].x1, dets[j].y1, dets[j].x2, dets[j].y2)
            if compute_iou(a, b) >= 0.40:
                iou40 += 1
            if _ios(a, b) >= 0.85:
                ios85 += 1
    return iou40, ios85


def _collect_candidates(det_svc: DetectionService, bgr: np.ndarray, conf: float, iou: float) -> List[TaggedDetection]:
    h, w = bgr.shape[:2]
    cfg = DetectionConfig(confidence_threshold=conf, iou_threshold=iou, imgsz=640, device=DevicePreference.AUTO, processing_mode=ProcessingMode.ORIGINAL)
    cands: List[TaggedDetection] = []
    g = det_svc.detect_image(bgr, config=cfg, annotate=False)
    for d in g.metadata.detections:
        cands.append(TaggedDetection(RawChairDetection(d.class_id, d.class_name, d.confidence, d.x1, d.y1, d.x2, d.y2), "global", None, False))
    tiles, _ = generate_tiles(w, h, tile_size=640, overlap_x=0.20, overlap_y=0.20)
    for tile in tiles:
        crop = np.ascontiguousarray(bgr[tile.y1 : tile.y2, tile.x1 : tile.x2])
        t = det_svc.detect_image(crop, config=cfg, annotate=False)
        for d in t.metadata.detections:
            touches = _touches_internal_tile_edge((d.x1, d.y1, d.x2, d.y2), tile, w, h)
            clipped = clip_bbox((d.x1 + tile.x1, d.y1 + tile.y1, d.x2 + tile.x1, d.y2 + tile.y1), w, h, min_side_px=DetectionDefaults.min_box_side_px)
            if clipped is not None:
                cands.append(TaggedDetection(RawChairDetection(d.class_id, d.class_name, d.confidence, *clipped), "tile", tile.index, touches))
    return cands


def main() -> None:
    manifest = json.loads(ANNOTATIONS_PATH.read_text(encoding="utf-8"))
    entries = manifest["entries"]
    prep = PreprocessingService(config=PreprocessingConfig(enable_resize=False))
    model_svc = ModelService()
    model_svc.warmup(DevicePreference.AUTO, imgsz=640)
    det_svc = DetectionService(model_service=model_svc)

    images = {e["filename"]: prep.process_file(BACKEND_DIR / e["relative_path"], mode=ProcessingMode.ORIGINAL).original_image for e in entries}

    all_results: Dict[str, Any] = {}
    for run_conf in (0.25, 0.15):
        cached = {e["filename"]: _collect_candidates(det_svc, images[e["filename"]], conf=run_conf, iou=0.45) for e in entries}
        methods = [
            "baseline_greedy",
            "refined_multisignal",
            "refined_unmatched_028",
            "refined_unmatched_030",
            "refined_unmatched_035",
            "soft_nms_gaussian",
            "wbf_conservative",
        ]
        summary: Dict[str, Any] = {}
        print(f"\n================ FUSION ABLATION (raw conf={run_conf:.2f}, iou=0.45) ================")
        for m in methods:
            cal_tot = hold_tot = cal_neg = hold_neg = cal_i40 = cal_i85 = all_i40 = all_i85 = 0
            c1 = c4 = c13 = c14 = n1 = 0
            verified_records = []
            sup_reasons_agg: Dict[str, int] = {}
            for e in entries:
                fn = e["filename"]
                cands = cached[fn]
                if m == "baseline_greedy":
                    kept = fuse_and_suppress_duplicates(cands).kept
                elif m == "refined_multisignal":
                    kept, sr = _run_refined(cands)
                    for k, v in sr.items(): sup_reasons_agg[k] = sup_reasons_agg.get(k, 0) + v
                elif m == "refined_unmatched_028":
                    kept, sr = _run_refined(cands, unmatched_tile_min_conf=0.28, unmatched_edge_min_conf=0.35)
                    for k, v in sr.items(): sup_reasons_agg[k] = sup_reasons_agg.get(k, 0) + v
                elif m == "refined_unmatched_030":
                    kept, sr = _run_refined(cands, unmatched_tile_min_conf=0.30, unmatched_edge_min_conf=0.38)
                    for k, v in sr.items(): sup_reasons_agg[k] = sup_reasons_agg.get(k, 0) + v
                elif m == "refined_unmatched_035":
                    kept, sr = _run_refined(cands, unmatched_tile_min_conf=0.35, unmatched_edge_min_conf=0.42)
                    for k, v in sr.items(): sup_reasons_agg[k] = sup_reasons_agg.get(k, 0) + v
                elif m == "soft_nms_gaussian":
                    kept = _run_soft_nms(cands, sigma=0.5, score_thr=run_conf)
                elif m == "wbf_conservative":
                    kept = _run_wbf(cands, iou_thr=0.50, score_thr=run_conf)
                else:
                    kept = []

                cnt = len(kept)
                i40, i85 = _overlap_stats(kept)
                all_i40 += i40
                all_i85 += i85
                verified_records.append((e["actual_count"], cnt, e["verification_status"]))
                if e["split"] == "calibration":
                    cal_tot += cnt
                    cal_i40 += i40
                    cal_i85 += i85
                    if e["group"] == "negative": cal_neg += cnt
                else:
                    hold_tot += cnt
                    if e["group"] == "negative": hold_neg += cnt
                if fn == "classroom_01.jpg": c1 = cnt
                if fn == "classroom_04.webp": c4 = cnt
                if fn == "classroom_13.jpg": c13 = cnt
                if fn == "classroom_14.jpg": c14 = cnt
                if fn == "negative_01.jpg": n1 = cnt

            agg = evaluate_dataset_counts(verified_records)
            row = {
                "method": m,
                "mae_verified_6": agg.mae,
                "exact_verified_6": agg.exact_match_rate,
                "cal_total": cal_tot,
                "hold_total": hold_tot,
                "neg_fp_cal": cal_neg,
                "neg_fp_hold": hold_neg,
                "all_iou40": all_i40,
                "all_ios85": all_i85,
                "c01": c1,
                "c04": c4,
                "c13": c13,
                "c14_gt2": c14,
                "neg01_gt0": n1,
                "suppression_reasons": sup_reasons_agg,
            }
            summary[m] = row
            print(
                f"  {m:22s} | MAE={agg.mae:.3f} negFP={cal_neg}+{hold_neg} | "
                f"iou40={all_i40:2d} ios85={all_i85:2d} | c01={c1:2d} c04={c4:2d} c13={c13:2d} c14={c14}(gt2) n01={n1}(gt0)"
            )
            if sup_reasons_agg:
                print(f"     reasons: {sup_reasons_agg}")
        all_results[f"conf_{run_conf:.2f}"] = summary

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved ablation results to {OUT_PATH}")


if __name__ == "__main__":
    main()
