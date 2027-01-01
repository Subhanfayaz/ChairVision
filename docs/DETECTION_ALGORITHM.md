# ChairVision — Detection Algorithm & Architecture Reference

This document describes the **Phase 3** chair detection, counting, visualization, comparison, and evaluation architecture. It clearly separates **traditional Digital Image Processing (DIP)** algorithms (Phase 2) from **pretrained deep learning inference** (YOLO11n).

---

## 1. Traditional DIP vs. Pretrained Deep Learning

| Stage | Technique Type | Implementation | Role in ChairVision |
| --- | --- | --- | --- |
| Safe decoding, EXIF transpose, channel/alpha normalization | Image Engineering | `image_validator.py` | Valid 3-channel BGR uint8 input |
| Resize, Gaussian, Bilateral, LAB-CLAHE, Gamma, Unsharp Mask | **Traditional DIP** | `image_filters.py`, `image_enhancement.py` | Enhance lighting/contrast/noise before inference |
| Grayscale, Canny edges, Directional morphological open/close, Histograms | **Traditional DIP** | `image_edges.py`, `image_histogram.py` | Analysis & visualization only (NEVER primary YOLO input) |
| Chair object detection & built-in NMS | **Deep Learning (Pretrained)** | `model_service.py`, `detection_service.py` (YOLO11n) | Localizes COCO class `56` (`chair`) bounding boxes |
| IoU geometry, clipping, duplicate suppression utility | Computational Geometry | `bounding_boxes.py` | Validation, remapping, future tiled inference |
| Spatial ordering, counting, stats, OpenCV annotation | Algorithmic Post-Processing | `chair_counter.py`, `visualization.py` | Deterministic numbering (`Chair 01..N`) & overlays |

> **Primary Input Contract:** YOLO11n receives **only** a valid 3-channel BGR uint8 image (`original_image` or `enhanced_image`). Grayscale, Canny, and morphological edge maps are never fed to YOLO11n.

---

## 2. YOLO11n Overview & COCO Chair Class

- **Model:** Official pretrained `yolo11n.pt` (`backend/weights/yolo11n.pt`, 5.4 MB, nano variant for fast edge/cloud execution).
- **Architecture:** Single-stage anchor-free CNN object detector (C3k2 backbone, SPPF, C2PSA attention, PAN-FPN neck, decoupled detection head).
- **Target class:** COCO dataset class **ID `56` — `chair`** (verified programmatically from `model.names` on load).
- **Class filtering:** Ultralytics `classes=[56]` plus defensive post-filter verification in `_extract_raw_detections`.
- **Device management (`ModelService`):**
  - Thread-safe single-load model reuse (`threading.RLock`).
  - Automatic device preference (`auto` → Apple MPS when available, else CPU).
  - Explicit `cpu` or `mps` selection with controlled MPS → CPU fallback on failure.
  - Portable path resolution via `CHAIRVISION_WEIGHTS_PATH` env var or backend-relative default (Railway-ready CPU execution).
  - Separate tracking for model init, cold-start inference, and warm inference timings (with `torch.mps.synchronize()`).

---

## 3. Detection Configuration (`DetectionConfig`)

| Parameter | Default | Allowed Range / Values | Env Variable Override |
| --- | --- | --- | --- |
| `model_name` | `yolo11n` | `yolo11n` | — |
| `confidence_threshold` | `0.25` | `0.10 – 0.90` | `CHAIRVISION_CONFIDENCE` |
| `iou_threshold` | `0.45` | `0.10 – 0.90` | `CHAIRVISION_IOU` |
| `imgsz` | `640` | `640`, `960`, `1280` | `CHAIRVISION_IMGSZ` |
| `max_det` | `300` | `1 – 1000` | `CHAIRVISION_MAX_DET` |
| `device` | `auto` | `auto`, `cpu`, `mps` | `CHAIRVISION_DEVICE` |
| `processing_mode` | `adaptive` | `original`, `balanced`, `low_light`, `adaptive` | `CHAIRVISION_MODE` |

If `raw_total >= max_det`, a truncation warning is automatically attached to `metadata.warnings`.

---

## 4. Bounding Box Representation & Mathematics

Each accepted detection is stored as `(x1, y1, x2, y2)` in **EXIF-normalized original image pixels**, plus derived `width`, `height`, `center_x`, `center_y`, and `[0, 1]` `normalized_bbox` coordinates.

### Intersection over Union (IoU)
$$\text{IoU}(A, B) = \frac{\text{area}(A \cap B)}{\text{area}(A \cup B)} = \frac{\max(0, \min(x_{2A}, x_{2B}) - \max(x_{1A}, x_{1B})) \cdot \max(0, \min(y_{2A}, y_{2B}) - \max(y_{1A}, y_{1B}))}{\text{area}(A) + \text{area}(B) - \text{area}(A \cap B)}$$

### Non-Maximum Suppression (NMS)
- Standard single-frame inference uses **Ultralytics built-in NMS** (`iou=cfg.iou_threshold`) — no redundant second NMS pass is applied.
- A reusable greedy class-agnostic `suppress_duplicate_boxes()` utility is implemented in `bounding_boxes.py` for future tiled inference, preserving overlapping distinct chairs whenever $\text{IoU} < \tau_{\text{dup}}$.

### Coordinate Transformation (No Double Scaling)
- Ultralytics handles its own **internal letterboxing** and returns `boxes.xyxy` in the coordinate space of the BGR array passed to `predict()`.
- Therefore, ChairVision **never** undoes YOLO letterboxing manually.
- If Phase 2 externally resized the image from $(W_0, H_0)$ to $(W_p, H_p)$, `CoordinateTransformSchema` maps detections back exactly **once**:
  $$x_0 = x_p \cdot \frac{W_0}{W_p}, \quad y_0 = y_p \cdot \frac{H_0}{H_p}$$

---

## 5. Chair Counting & Spatial Numbering (`chair_counter.py`)

Deterministic **row-major (top-to-bottom, left-to-right)** ordering:
1. Compute `center_y` and `height` of every accepted chair box; let $h_{\text{med}} = \text{median}(\text{heights})$.
2. Sort detections by `center_y`.
3. Group into horizontal rows using tolerance `0.65 * h_med` against the row's running mean `center_y` anchor.
4. Sort rows ascending by row anchor; within each row, sort ascending by `center_x` (tie-break: `x1`, `y1`, descending `confidence`).
5. Assign sequential `chair_number = 1..N` and zero-padded `chair_id` (`chair_01`, `chair_02`, …).

When `total_chairs == 0`, `min_confidence`, `max_confidence`, and `mean_confidence` are returned as `null`.

---

## 6. Original vs. DIP-Enhanced Comparison (`ComparisonService`)

Both images run independently with **identical** weights, `confidence_threshold`, `iou_threshold`, `imgsz`, and `max_det`. To separate the effect of **resizing** from **enhancement**, `controlled_same_size=True` (`--same-size`) resizes the original input identically before inference.

> **Important:** Higher detected count, higher mean confidence, or improved brightness/sharpness do **not** guarantee higher accuracy. Accuracy must be evaluated against independently verified ground truth.

---

## 7. Ground-Truth Evaluation Formulas (`evaluation.py`)

### Counting Metrics (Verified Entries Only)
$$\text{signed\_error}_i = p_i - y_i, \qquad \text{abs\_error}_i = |p_i - y_i|$$
$$\text{pct\_error}_i = \begin{cases} \frac{|p_i - y_i|}{y_i} \times 100\% & y_i > 0 \\ \text{null} & y_i = 0 \end{cases}$$
$$\text{MAE} = \frac{1}{N}\sum_{i=1}^N |p_i - y_i|, \qquad \text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^N (p_i - y_i)^2}, \qquad \text{Exact Match Rate} = \frac{\#\{i : p_i = y_i\}}{N}$$

### Bounding-Box Detection Metrics (Verified Boxes Only)
Using greedy **one-to-one IoU matching** sorted by descending confidence at $\text{IoU} \ge 0.50$:
$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

Precision, recall, and F1 are **never** calculated from chair counts alone. Zero denominators return `null`.

---

## 8. Future Mobile & Cloud Compatibility
- **Flutter / iPhone (Phase 6–7):** Decoupled Pydantic schemas serialize cleanly to JSON for FastAPI endpoints (Phase 5). iPhone HEIC/MPO images should be converted to standard JPEG client-side or decoded safely in Phase 5.
- **Railway Cloud (Phase 8):** No macOS-specific dependencies in core logic, automatic CPU fallback, portable `CHAIRVISION_WEIGHTS_PATH`, no database, no permanent user photo storage.
