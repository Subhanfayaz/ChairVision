# ChairVision — Phase 3 Detection Test, Benchmark & Calibration Results

> **Verification Disclaimer:** All counts below are **model predictions** on real downloaded photographs with **`ground_truth_status = unverified`**. No ground-truth counts or quantitative accuracy claims (MAE, RMSE, Precision, Recall, F1) are fabricated. Visual observations are explicitly labeled as apparent qualitative notes.

---

## 1. Classroom Image Batch Results (`ADAPTIVE`, `conf=0.25`, `iou=0.45`, `imgsz=640`, `device=mps`)

Source data: [batch_summary.json](file:///Users/subhanfayaz/Development/ChairVision/backend/results/detection/batch_summary.json), [batch_summary.csv](file:///Users/subhanfayaz/Development/ChairVision/backend/results/detection/batch_summary.csv)

| Image | Orig Dim | Orig Count (Mean Conf) | Enh Count (Mean Conf) | Diff | DIP (ms) | Inf Orig/Enh (ms) | Applied DIP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `classroom_01.jpg` | 4032×3024 | 24 (42.3%) | 22 (48.9%) | -2 | 524.6 | 283.5 / 936.1* | `resize_aspect_ratio`, `bilateral_filter` |
| `classroom_02.jpg` | 2074×1234 | 17 (47.1%) | 19 (45.5%) | +2 | 107.6 | 275.6 / 8.2 | `resize_aspect_ratio` |
| `classroom_03.jpg` | 800×498 | 14 (55.3%) | 14 (55.3%) | 0 | 22.1 | 127.0 / 17.2 | `none` |
| `classroom_04.webp` | 720×480 | 9 (53.3%) | 9 (53.3%) | 0 | 36.7 | 210.8 / 16.3 | `none` |
| `classroom_05.jpg` | 1024×640 | 2 (63.6%) | 2 (63.9%) | 0 | 47.2 | 20.6 / 7.5 | `bilateral_filter` |
| `classroom_06.jpg` | 1024×525 | 0 (n/a) | 0 (n/a) | 0 | 31.1 | 174.7 / 7.4 | `adaptive_gamma`, `clahe_lab` |
| `classroom_07.jpg` | 1023×620 | 19 (48.2%) | 20 (46.8%) | +1 | 48.3 | 21.2 / 9.3 | `bilateral_filter`, `adaptive_gamma`, `clahe_lab` |
| `classroom_08.jpg` | 1024×512 | 0 (n/a) | 0 (n/a) | 0 | 46.6 | 189.6 / 14.0 | `bilateral_filter`, `adaptive_gamma`, `clahe_lab` |
| `classroom_10.jpg` | 1024×576 | 15 (52.6%) | 15 (**61.6%**) | 0 | 34.0 | 21.0 / 7.6 | `adaptive_gamma`, `clahe_lab` |
| `classroom_11.jpg` | 1024×576 | 11 (44.3%) | 11 (44.3%) | 0 | 30.9 | 19.4 / 8.7 | `none` |
| `classroom_12.jpg` | 1024×683 | 0 (n/a) | 0 (n/a) | 0 | 49.5 | 20.1 / 24.4 | `adaptive_gamma`, `clahe_lab` |
| `classroom_13.jpg` | 1024×768 | 11 (60.4%) | 11 (60.4%) | 0 | 45.4 | 18.3 / 13.5 | `none` |
| `classroom_14.jpg` | 1024×768 | 2 (61.6%) | 2 (61.6%) | 0 | 46.7 | 17.5 / 7.6 | `none` |
| `classroom_16.jpg` | 1024×768 | 16 (43.3%) | 16 (43.3%) | 0 | 40.2 | 13.7 / 7.8 | `none` |
| `classroom_17.jpg` | 1024×682 | 6 (49.0%) | 6 (49.0%) | 0 | 42.3 | 21.6 / 10.2 | `none` |
| `classroom_18.jpg` | 1023×682 | 0 (n/a) | 0 (n/a) | 0 | 47.6 | 15.6 / 7.1 | `bilateral_filter` |
| `classroom_19.jpg` | 682×1023 | 0 (n/a) | 0 (n/a) | 0 | 51.2 | 95.9 / 7.4 | `bilateral_filter` |
| `classroom_20.jpg` | 1024×768 | 0 (n/a) | 0 (n/a) | 0 | 52.2 | 19.1 / 5.5 | `bilateral_filter` |

*\*Note: First MPS inference at a new input shape (`1280×960` vs `4032×3024`) triggers Metal kernel compilation overhead; steady-state warm MPS latency is reported in Section 4.*

### Controlled Same-Size Comparison (`--same-size`)
Separating resizing from enhancement:
- **`classroom_02.jpg`** (`2074×1234` → both `1280×762`): `orig=19 (45.5%)`, `enh=19 (45.5%)`, `diff=0`. The earlier `+2` difference (`17 → 19`) was **caused entirely by resizing**, not enhancement (since `adaptive` skipped enhancement).
- **`classroom_01.jpg`** (`4032×3024` → both `1280×960`): `orig=23 (48.2%)`, `enh=22 (48.9%)`, `diff=-1`. Resizing accounted for `24 → 23`, and `bilateral_filter` accounted for `23 → 22` (`+0.7%` mean confidence).

---

## 2. Negative Test Images Results (No Visible Chairs)

| Image | Scene Category | Orig Count | Enh Count | False Positives | Device |
| --- | --- | --- | --- | --- | --- |
| `negative_01.jpg` | `empty_corridor` | 0 | 0 | 0 | `mps` |
| `negative_02.jpg` | `empty_corridor` (cart/aisle) | 0 | 0 | 0 | `mps` |
| `negative_03.jpg` | `empty_gymnasium` (outdoor hoop) | 0 | 0 | 0 | `mps` |
| `negative_04.jpg` | `empty_outdoor_wall` (brick arch) | 0 | 0 | 0 | `mps` |
| `negative_05.jpg` | `empty_parking_garage` | 0 | 0 | 0 | `mps` |

Result: **0 false positives across all 5 negative images** in both original and enhanced modes.

---

## 3. Apparent Qualitative Observations (Visual Inspection)
- **Dark backlit lift (`classroom_10.jpg`):** `adaptive_gamma + clahe_lab` visibly illuminated dark foreground chairs and raised mean confidence **52.6% → 61.6%** (+9.0 pts) on the same 15 chairs (e.g., `Chair 14`: `29% → 62%`, `Chair 09`: `30% → 61%`).
- **Missed small/distant chairs (`classroom_01.jpg`):** At `imgsz=640`, many middle/back-row tablet-arm chairs were missed. Raising `imgsz` to `960` / `1280` increased detected count from `22 → 46 → 52`.
- **Extreme lighting & JPEG quantization (`classroom_06.jpg`):** Near-black JPEG shadow blocks stretched into blocky compression artifacts under gamma + CLAHE; 0 chairs detected.
- **Unusual viewpoints & tightly stacked seating (`classroom_08.jpg`, `classroom_12.jpg`, `classroom_20.jpg`):** Auditorium rear-tier seating, derelict overhead chairs, and tightly stacked folding chairs all produced 0 detections at `imgsz=640` (and `classroom_20` remained 0 even at `1280`).
- **Cluttered distant B&W interiors (`classroom_18.jpg`, `classroom_19.jpg`):** 0 detections due to scale, clutter, and grayscale historic/library framing.

---

## 4. CPU vs. Apple M5 MPS Performance Benchmark

Representative subset: `classroom_01.jpg`, `classroom_11.jpg`, `classroom_20.jpg` (`2` warm-up runs, `5` timed repeats/image, MPS synchronized).
Model init time: **`~33–35 ms`**. Source: [benchmark_results.json](file:///Users/subhanfayaz/Development/ChairVision/backend/results/benchmarks/benchmark_results.json).

| Device | `imgsz` | Cold Start (ms) | Warm Avg (ms) | Warm Median (ms) | Min–Max (ms) | Avg DIP (ms) | Avg Ann (ms) | Avg Total (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CPU | 640 | 459.2 | 18.6 | 19.3 | 16.5–19.9 | 166.0 | 2.1 | 186.6 |
| CPU | 960 | 42.2 | 36.6 | 39.4 | 29.0–40.9 | 166.0 | 2.6 | 205.1 |
| CPU | 1280 | 69.2 | 62.4 | 66.2 | 53.4–67.2 | 166.0 | 2.6 | 231.0 |
| MPS | 640 | 282.2 | 13.3 | **8.5** | 5.3–90.5 | 166.0 | 1.9 | 181.2 |
| MPS | 960 | 378.3 | 15.7 | **10.6** | 8.5–90.3 | 166.0 | 2.6 | 184.3 |
| MPS | 1280 | 141.0 | 28.8 | **23.4** | 13.8–137.6 | 166.0 | 2.5 | 197.2 |

*Key insight:* On Apple M5, warm MPS median inference is **2.3×–3.7× faster** than CPU across `640–1280`, while CPU remains completely practical (~19–62 ms) for Railway cloud deployment!

---

## 5. Staged Exploratory Calibration Results

Subset: `classroom_01.jpg`, `classroom_05.jpg`, `classroom_10.jpg`, `classroom_16.jpg`, `classroom_20.jpg` (`device=mps`).
Source: [calibration_results.json](file:///Users/subhanfayaz/Development/ChairVision/backend/results/calibration/calibration_results.json).

### Stage 1 — Confidence Sweep (`iou=0.45`, `imgsz=640`, `adaptive`)
| Confidence | Avg Count | Avg Mean Conf | Avg Inf (ms) |
| --- | --- | --- | --- |
| `0.15` | 17.60 | 47.2% | 140.8 (cold shape spike) |
| `0.25` | 11.00 | 54.4% | 8.8 |
| `0.35` | 8.80 | 57.6% | 8.8 |
| `0.45` | 6.00 | 67.9% | 8.8 |

### Stage 2 — NMS IoU Sweep (`conf=0.25`, `imgsz=640`, `adaptive`)
| IoU | Avg Count | Avg Mean Conf | Avg Inf (ms) |
| --- | --- | --- | --- |
| `0.40` | 10.80 | 54.6% | 9.1 |
| `0.45` | 11.00 | 54.4% | 8.9 |
| `0.55` | 11.00 | 54.4% | 9.2 |

### Stage 3 — Resolution Sweep (`conf=0.25`, `iou=0.45`, `adaptive`)
| `imgsz` | `classroom_01` | `classroom_05` | `classroom_10` | `classroom_16` | `classroom_20` | Avg Count | Avg Conf | Avg Inf (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `640` | 22 | 2 | 15 | 16 | 0 | 11.00 | 54.4% | 9.3 |
| `960` | **46** | 2 | 16 | 18 | 0 | 16.40 | 56.4% | 59.5 |
| `1280` | **52** | 2 | 16 | 18 | 0 | 17.60 | 59.4% | 82.3 |

### Stage 4 — Mode Sweep (`conf=0.25`, `iou=0.45`, `imgsz=640`)
| Mode | Avg Count | Avg Mean Conf | Avg Inf (ms) | Avg Total (ms) |
| --- | --- | --- | --- | --- |
| `original` | 11.40 | 50.5% | 8.9 | 190.0 |
| `balanced` | 11.40 | 52.6% | 6.8 | 134.1 |
| `low_light` | 10.60 | 53.4% | 6.6 | 143.5 |
| `adaptive` | 11.00 | **54.4%** | 6.5 | 128.9 |

### Candidate Recommendations for Phase 4 (Not Locked — Pending Verified Ground Truth)
- **`imgsz=960` or `1280`** is the strongest candidate improvement for dense classrooms (`+109%` to `+136%` more detections on `classroom_01.jpg` with only `10–23 ms` warm MPS or `39–66 ms` CPU latency).
- **`confidence=0.25`, `iou=0.45`, `mode=adaptive`** remain sensible configurable defaults until verified ground-truth bounding boxes allow proper Precision/Recall/F1 and MAE optimization.
