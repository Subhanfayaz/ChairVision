# ChairVision — Accuracy Evaluation & Limitations (Updated Phase 7B)

## 1. Dataset Verification Status (`backend/test_images/evaluation/annotations.json`)

- **Total images:** `23` (`18` classroom/chair + `5` negative no-chair)
- **Independently verified:** **`6`** (`classroom_14.jpg` = `2` chairs on holdout; `negative_01.jpg`–`negative_05.jpg` = `0` chairs split `2` cal / `3` holdout)
- **Unverified:** **`17`** (dense/occluded/cropped/out-of-scope scenes — independently re-inspected in Phase 7B; `classroom_04.webp`, `classroom_05.jpg`, `classroom_10.jpg`, `classroom_13.jpg` retain honest `unverified` status due to partial edge/background ambiguity)
- **Verified bounding boxes:** `0` images (therefore **precision, recall, and F1 are not reported** — never fabricated from count-only annotations).

---

## 2. Verified Counting Metrics (Phase 7B)

| Configuration | `n` Verified | MAE | RMSE | Mean Signed Err | Exact Match | Overcount | Undercount |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline `global_640` (`conf=0.25`) | `6` | `0.0000` | `0.0000` | `0.0000` | `100.0%` | `0.0%` | `0.0%` |
| Baseline `global_960` (`conf=0.25`) | `6` | `0.1667` | `0.4082` | `+0.1667` | `83.3%` | `16.7%` | `0.0%` |
| Baseline `global_1280` (`conf=0.25`) | `6` | `0.3333` | `0.8165` | `+0.3333` | `83.3%` | `16.7%` | `0.0%` |
| Baseline `FUSED` (`conf=0.25`) | `6` | `0.5000` | `1.2247` | `+0.5000` | `83.3%` | `16.7%` | `0.0%` |
| **Refined `FUSED` (`conf=0.25`)** | **`6`** | **`0.1667`** | **`0.4082`** | **`+0.1667`** | **`83.3%`** | **`16.7%`** | **`0.0%`** |
| **Refined `AUTO` (`conf=0.25`)** | **`6`** | **`0.0000`** | **`0.0000`** | **`0.0000`** | **`100.0%`** | **`0.0%`** | **`0.0%`** |

> Because only `1` positive image (`classroom_14.jpg`) is verified, all recommendations remain **preliminary** until verified campus classroom photographs with bounding boxes are evaluated (Phase 9).

---

## 3. Observed False-Positive & Model Limitations

Visual inspection of Phase 7B diagnostic overlays confirmed remaining pretrained `YOLO11n` limitations that geometric fusion alone cannot remove:

- **Furniture confusion (`classroom_04.webp`):** Pretrained `YOLO11n` occasionally labels a brown wooden desk or red podium as `chair`.
- **Writing tablets (`classroom_01.jpg` & mobile Test B):** Attached tablet arms can trigger partial boxes; the unmatched-tile guard (`0.35` / `0.42`) curbs low-confidence tablet fragments, while high-confidence tablet detections remain a model-level limitation.
- **No chair-subtype classification:** COCO class `56` (`chair`) does not distinguish plastic, wooden, metal, office, or tablet-arm designs.
- **Model size decision:** Retain `YOLO11n` (~5.4 MB) for now; larger pretrained `YOLO11s` (~19 MB) or custom fine-tuning on annotated university classrooms should be revisited only after real campus ground truth is collected.
