# ChairVision — Phase 7B Test & Experiment Results

All results below were measured directly on Apple Silicon M5 (macOS 27.3, Python 3.11.18, `YOLO11n`). Exact mobile test photo is not locally present and was not fabricated.

---

## 1. Automated Backend Test Suite

- **Command:** `cd backend && PYTHONPATH=. .venv/bin/pytest -v`
- **Result:** **112 passed, 0 failed, 0 skipped** (`2.21s`)
  - **97** existing Phase 2–5 tests preserved intact.
  - **15** new Phase 7B regression tests in [`test_phase7b_refinement.py`](../backend/tests/test_phase7b_refinement.py) covering geometry metrics, overlapping tile dups, cross-source offset dups, adjacent distinct chairs, foreground/background chairs, border vs. internal-edge fragments, nested containment fragments, unmatched-tile FP guard (including `global_pass_ran=True` with `0` global detections), no transitive merging, permutation determinism, empty detections & unique IDs, max tile limits, `AUTO` escalation & single-inference reuse, and extended evaluation metrics.
- **Flutter:** No files in `mobile/` were modified during Phase 7B; prior Phase 6 status (`14/14` tests passing, `flutter analyze` `0` errors / `0` warnings) remains unchanged.

---

## 2. Before vs. After — Verified Dataset (6 Verified: 1 Positive + 5 Negative, 17 Unverified)

| Config | All Verified MAE | RMSE | Exact Rate | Mean Signed Err | Neg FPs (5) | All-23 `IoU≥0.40` | All-23 `IoS≥0.85` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline `FUSED` (`conf=0.25`) | `0.5000` | `1.2247` | `83.3%` | `+0.5000` | `3` | `17` | `13` |
| **Refined `FUSED` (`conf=0.25`)** | **`0.1667`** | **`0.4082`** | **`83.3%`** | **`+0.1667`** | **`1`** | **`10`** | **`7`** |
| Baseline `FUSED` (`conf=0.15`) | `0.8333` | — | — | — | `4` | `23` | `32` |
| **Refined `FUSED` (`conf=0.15`)** | **`0.3333`** | **`0.5774`** | **`66.7%`** | **`+0.3333`** | **`1`** | **`14`** | **`25`** |
| **Refined `AUTO` (`conf=0.25`)** | **`0.0000`** | **`0.0000`** | **`100.0%`** | **`0.0000`** | **`0`** | — | — |

### Calibration vs. Holdout Split (Verified Entries Only)
- **Refined `FUSED` (`conf=0.25`):**
  - Calibration (`n=2` verified negatives): `MAE=0.5000`, `RMSE=0.7071`, `exact=50.0%`, `overcount=50.0%`, `undercount=0.0%`.
  - Holdout (`n=4`: `classroom_14.jpg`=2 + 3 negatives): **`MAE=0.0000`, `RMSE=0.0000`, `exact=100.0%`**.
- **Refined `AUTO` (`conf=0.25`):**
  - Calibration (`n=2`): **`MAE=0.0000`, `exact=100.0%`**.
  - Holdout (`n=4`): **`MAE=0.0000`, `exact=100.0%`**.

> Note: Precision, recall, and F1 are **not** computed from count-only annotations because verified bounding-box annotations do not yet exist in `annotations.json`.

---

## 3. Baseline Calibration Sweeps (11 Calibration Images)

### Confidence Sweep (`iou=0.45`)
| Strategy | `0.15` | `0.20` | `0.25` | `0.30` | `0.35` |
| --- | --- | --- | --- | --- | --- |
| `global_640` (total / negFP) | `101 / 0` | `87 / 0` | `77 / 0` | `64 / 0` | `54 / 0` |
| `global_960` (total / negFP) | `128 / 2` | `117 / 2` | `102 / 1` | `89 / 1` | `77 / 1` |
| `fused_640` (total / negFP) | `176 / 4` | `159 / 4` | `148 / 3` | `138 / 3` | `129 / 1` |

### NMS IoU Sweep (`conf=0.25`)
| Strategy | `0.35` | `0.40` | `0.45` | `0.50` | `0.55` | `0.60` |
| --- | --- | --- | --- | --- | --- | --- |
| `global_960` (total / `IoS≥0.75`) | `101 / 6` | `102 / 7` | `102 / 7` | `105 / 10` | `105 / 10` | `107 / 12` |
| `fused_640` (total / `IoS≥0.75`) | `144 / 10` | `146 / 11` | `148 / 16` | `149 / 17` | `148 / 16` | `148 / 16` |

### Same-Size DIP Mode Comparison (`global_960`, `conf=0.25`, 11 Calibration Images)
- `original`: `total=102`, avg mean conf `0.5535`, DIP `0.0 ms`
- `adaptive`: `total=102` (`0` diff on every image), avg mean conf `0.5507`, DIP `89.6 ms`
- `balanced`: `total=99`, avg mean conf `0.5843`, DIP `98.7 ms`
- `low_light`: `total=104`, avg mean conf `0.5403`, DIP `135.4 ms`

---

## 4. `AUTO` Profile Escalation Fix Verified

| Image | Dimensions | Baseline `AUTO` | **Refined `AUTO`** |
| --- | --- | --- | --- |
| `classroom_01.jpg` | `4032×3024` | `fused/640` (`cnt=82`) | `fused/640` (`cnt=73`, small=`0.67`) |
| `classroom_02.jpg` | `2074×1234` | `global/960` (`cnt=27`) | `fused/640` (`cnt=43`, small=`0.53`) |
| `classroom_03.jpg` | `800×498` | `global/640` (`cnt=14` — **bug**) | **`global/960` (`cnt=29`)** |
| `classroom_04.webp` | `720×480` | `global/640` (`cnt=9` — **bug**) | **`global/960` (`cnt=10`)** |
| `negative_01..05` | varied | `global/640` (`cnt=0`) | `global/640` (`cnt=0`, **single inference**) |

Saved artifacts: `backend/results/phase7b/baseline/`, `backend/results/phase7b/ablation_results.json`, `backend/results/phase7b/refined/` (including `*_before_after_fusion.jpg` and `refined_contact_sheet.jpg`).
