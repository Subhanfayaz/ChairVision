# ChairVision — Detection Accuracy Refinement (Phase 7B)

## 1. Problem Statement & Real Mobile Testing Context

Physical iPhone 13 testing on a classroom photograph (visually estimated ~6 distinct chairs including partially visible chairs and attached writing tablets) produced:

| Test | Profile | Resolution / Mode | Conf | IoU | Detected | Mean Conf | Inf Time | Observed Issues |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | `AUTO` | Global `640` | `0.25` | `0.45` | `4` | `63.1%` | `16.3 ms` | Missed background chairs |
| B | `HIGH_ACCURACY` | Fused `9` tiles (`ts=640`) | `0.15` | `0.45` | `11` | `43.1%` | `84.8 ms` | Duplicates, partial fragments, writing-tablet FPs |
| C | `BALANCED` | Global `960` | `0.25` | `0.45` | `5` | `65.5%` | `28.7 ms` | Missed 1 partially visible background chair |

> **Important limitation:** The exact mobile test photograph is **not** stored locally inside `backend/test_images/`. All quantitative experiments in Phase 7B were executed on the existing 23 downloaded images (`18` classroom/chair + `5` verified empty negatives) without fabricating reproduction of the mobile photo. The reported count of `6` is a visual estimate, never hard-coded as an optimization target.

---

## 2. Confirmed Root Causes

1. **`AUTO` `>= 8` Escalation Bug ([profile_service.py](../backend/app/services/profile_service.py)):** Previously required `longest >= 960 or lum < 85.0` alongside `probe_count >= 8`. Confirmed live on `classroom_03.jpg` (`800×498`, `lum=122.8`, `probe_count=14`) and `classroom_04.webp` (`720×480`, `lum=149.2`, `probe_count=9`), both of which remained stuck at `global/640`.
2. **Low-Confidence Tiled Overcounting (`conf=0.15`):** On the 11 calibration images, lowering `FUSED` confidence from `0.25` → `0.15` inflated predicted count `148 → 176`, raised negative FPs `3 → 4`, and nearly doubled overlapping pairs (`IoS >= 0.75`: `16 → 31`).
3. **Uncorroborated Tile False Positives (Loss of Global Context):** On verified empty dark corridor `negative_01.jpg`, `global_640` produced **`0` FPs**, whereas `tiled_640` hallucinated `8` raw tile detections (`3` surviving at `conf=0.25`, `4` at `conf=0.15`).
4. **Cross-Source / Cross-Tile Offset Duplicates:** Slightly shifted global-vs-tile or tile-vs-tile boxes of the same chair occasionally sat in the `IoU ∈ [0.38, 0.49]` gap below the single `IoU >= 0.50` rule (`17` surviving `IoU >= 0.40` pairs across 23 baseline images).
5. **Silent Guard Bypass on Zero-Chair Global Pass (caught during Phase 7B verification):** Checking `any(c.source == "global" for c in candidates)` disabled the unmatched-tile FP guard whenever the global pass returned `0` chairs (precisely on empty corridors like `negative_01.jpg`). Fixed by passing explicit `global_pass_ran=True`.
6. **Redundant `AUTO` Inference on Kept `global/640`:** When `AUTO` kept `global/640` with `annotate=True`, it ran YOLO11n inference a second time just to render the banner. Now reuses `probe_out`.

---

## 3. Summary of Refinements Implemented

- **New Geometric Utilities ([bounding_boxes.py](../backend/app/utils/bounding_boxes.py)):** `compute_ios`, `compute_normalized_center_distance`, `compute_area_ratio`, `compute_aspect_similarity`.
- **Refined Multi-Signal Fusion ([tiling_service.py](../backend/app/services/tiling_service.py)):**
  - Deterministic interior-first ordering with coordinate tie-breaks.
  - Classic `IoU >= 0.50`, fragment/containment `IoS >= 0.85` (smaller box), plus **cross-source / cross-tile offset duplicate suppression** (`IoU >= 0.38`, `area_ratio >= 0.50`, `aspect_sim >= 0.55`, `norm_center_dist <= 0.22`).
  - Conservative **unmatched low-confidence tile FP guard** in `FUSED` mode (`unmatched_tile_min_confidence=0.35`, `unmatched_edge_min_confidence=0.42`, `global_corroboration_iou=0.20`, gated by explicit `global_pass_ran=True`).
  - Richer provenance on `TaggedDetection` (`tile_bounds`, `min_internal_edge_dist_px`, `suppression_reason`).
- **Scene-Aware `AUTO` Profile ([profile_service.py](../backend/app/services/profile_service.py)):**
  - Escalates unconditionally to `global/960` when `probe_count >= 8`.
  - Escalates high-res (`longest >= 1600`) scenes with small/low-conf/overlapping chairs (`low_conf_ratio >= 0.35`, `small_box_ratio >= 0.20`, or `overlap_pairs >= 1`) to `global/960`.
  - Escalates high-res dense/small-chair scenes (`probe_count >= 16` or `probe_count >= 10` with `small_box_ratio >= 0.25`) to refined `FUSED`.
  - Never escalates when `probe_count == 0` (keeps `negative_01..05` at `0` FPs).
  - Reuses `probe_out` when keeping `global/640`.
- **Extended Evaluation Metrics ([evaluation.py](../backend/app/utils/evaluation.py)):** Added `mean_signed_error`, `overcount_rate`, and `undercount_rate`.

---

## 4. Model & DIP Policy Notes

- **Model Retained:** Official pretrained `YOLO11n` (`backend/weights/yolo11n.pt`, ~5.4 MB) remains primary. `YOLO11s` (~19 MB) was **not** downloaded or substituted in Phase 7B; future campus ground-truth testing (Phase 9) should determine whether custom fine-tuning on university tablet-arm chairs is warranted.
- **DIP Modes Preserved:** Same-size calibration ablation at `global_960` showed `adaptive` DIP added `~89.6 ms` avg with `0` net count changes across the 11 calibration images (`102 → 102`). All 4 DIP modes remain intact for educational analysis and challenging lighting scenes, without claiming enhancement always improves detection.
- **API & Flutter Compatibility:** Zero breaking changes to FastAPI routes, request fields, or response schemas. Flutter does **not** require rebuilding.
