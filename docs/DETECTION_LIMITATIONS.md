# ChairVision — Detection Limitations & Future Improvement Paths

This document records verified limitations discovered during **Phase 3** testing on real photographs so that expectations for university testing (Phase 9) remain realistic and scientifically honest.

---

## 1. Pretrained YOLO11n Model Limitations
- **Small and distant chairs:** At `imgsz=640`, dense wide classrooms (`classroom_01.jpg`) lose many mid- and back-row chairs (`22` detected vs. `46` at `960` and `52` at `1280`).
- **Specialized classroom seating & extreme viewpoints:** Pretrained COCO `chair` class struggles with tiered auditorium seating seen from behind (`classroom_08.jpg`), derelict/damaged rows (`classroom_12.jpg`), tightly stacked folding chairs viewed overhead (`classroom_20.jpg`), and tablet-arm chairs partially obscured by writing surfaces.
- **Occlusion & completely hidden chairs:** A single 2D photograph cannot reliably count chairs completely hidden behind desks, pillars, walls, or other chairs.
- **Cluttered distant grayscale interiors:** `classroom_18.jpg` and `classroom_19.jpg` returned `0` detections due to tiny chair scale, architectural clutter, and B&W tonal compression.
- **Not every chair design is covered:** Custom stools, backless benches, or futuristic integrated furniture may be missed or under-confident with COCO-pretrained YOLO11n.

---

## 2. DIP Preprocessing & Image Quality Limitations
- **Enhancement does NOT always improve detection:** Higher luminance, contrast, or sharpness do not guarantee higher recall or precision. Always verify against ground truth.
- **Resizing vs. enhancement confounding:** On high-resolution photos (`>1280 px`), `ADAPTIVE` mode downscales before inference. Use `controlled_same_size=True` (`--same-size`) to measure pure enhancement effects.
- **Severe shadow quantization:** In ultra-dark JPEG images (`classroom_06.jpg`), near-black pixels suffer 8-bit compression blocking; gamma + CLAHE stretches those blocks into visible artifacts without recovering lost chair contours.
- **MPO / HEIC iPhone formats:** One candidate university URL (`BREN-3526-Slide2.jpg`) used the `MPO` container, which is common on modern iPhone cameras. Phase 5 (FastAPI) and Phase 6 (Flutter) should normalize HEIC/MPO photos to standard single-frame JPEG.
- **Ultralytics `PIL.Image.open` monkey-patch:** `ultralytics 8.4.253` patches `PIL.Image.open` globally to attempt `pip install pi-heif` on `UnidentifiedImageError`. `image_validator.py` now bypasses that patch cleanly.

---

## 3. Dataset & Evaluation Limitations
- **Ground truth is currently `unverified`:** Predicted chair counts from Phase 3 are **not** accuracy measurements. Phase 4 must establish verified counts (and ideally bounding boxes) before tuning thresholds permanently.
- **Automated web feed noise:** Public tag feeds occasionally return off-topic images (e.g., `classroom_09.jpg` portrait and `classroom_15.jpg` sign — both caught and removed by manual visual QA).

---

## 4. Architecture Prepared for Future Phases (Not Yet Implemented)
1. **Higher-resolution inference (`imgsz=960` / `1280`):** Already configurable and empirically promising in Phase 3 calibration.
2. **Tiled / SAHI-style inference:** `suppress_duplicate_boxes()` is ready in `bounding_boxes.py` to merge overlapping tile predictions cleanly.
3. **Larger YOLO11 variants (`yolo11s` / `yolo11m`):** Drop-in compatible via `CHAIRVISION_WEIGHTS_PATH` in `ModelService`.
4. **Custom fine-tuning:** Can target university tablet-arm chairs, auditorium seats, and stacked folding chairs in future academic extensions.
