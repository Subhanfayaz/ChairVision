# ChairVision — Overlapping Tiled Inference & Detection Fusion

Implemented in [tiling_service.py](file:///Users/subhanfayaz/Development/ChairVision/backend/app/services/tiling_service.py).

## 1. Why Tiled Inference?
In wide high-resolution classroom photographs (e.g., `4032×3024` GWU `classroom_01.jpg`), downscaling to `640` shrinks distant chairs to `< 12 px` tall, causing severe recall loss. Slicing the **original-resolution** image into overlapping tiles preserves native pixel detail for small/distant chairs.

## 2. Tile Generation (`generate_tiles`)
- **Axis start spacing:** Evenly distributed across `[0, length - tile_size]` with `n_intervals = ceil((length - tile_size) / round(tile_size * (1 - overlap)))`.
- **Properties:** Guarantees 100% boundary coverage (portrait, landscape, and small images), minimum overlap ratio honored, zero unnecessary padding, zero redundant trailing tiles.
- **Safety limits:** `max_image_dimension = 8192`, `max_tiles = 25`, `max_accepted_detections = 500`. Explicit warnings are emitted whenever a safety limit is reached (never silent truncation).
- **Sequential execution:** Tiles run one-by-one to keep RAM manageable on 16 GB laptops and future Railway CPU containers.

## 3. Coordinate Transformation
Tile-local boxes `(lx1, ly1, lx2, ly2)` returned by Ultralytics (which already undoes YOLO's internal letterboxing) are mapped **exactly once** to original-image coordinates:

$$x_1 = x_{1,\text{tile}} + lx_1, \quad y_1 = y_{1,\text{tile}} + ly_1$$

and clipped to `[0, W] × [0, H]`.

## 4. Global + Tiled Fusion Strategy (`fuse_and_suppress_duplicates`)
1. Candidates from optional full-image global inference (`source="global"`) and all tiles (`source="tile"`) are sorted by: interior (non-truncated) first → descending confidence → descending box area.
2. A candidate $c$ is suppressed against an already-kept box $k$ if:
   - $\text{IoU}(c, k) \ge 0.50$ (probable duplicate across overlapping tiles/global), **OR**
   - $\text{containment}(c, k) = \frac{\text{area}(c \cap k)}{\min(\text{area}(c), \text{area}(k))} \ge 0.85$ **and** $\text{area}(c) < 0.90 \cdot \text{area}(k)$ **and** ($c$ touches an internal tile edge OR $c.\text{conf} < k.\text{conf}$).
3. Distinct nearby overlapping chairs keep low IoU and are **preserved**.
4. Accepted detections are re-numbered deterministically via `count_and_number_chairs()`.

## 5. Native vs. Resized Tiling Ablation (`classroom_01.jpg`, `4032×3024`)
| Input Resolution | Tiles | Fused Count | Mean Conf | Total Time (MPS) |
| --- | --- | --- | --- | --- |
| **Native `4032×3024`** | 25 | **82** | **56.1%** | 240.1 ms |
| Resized `1280×960` | 6 | 54 | 50.6% | 62.9 ms |

Preserving full resolution before slicing recovered **+28 more detections (+51.9%)** and **+5.5 pts mean confidence**.

## 6. Tile Size & Overlap Sweep (`classroom_01.jpg`, Fused)
| `tile_size` | `overlap` | Tiles | Pre-Fusion | Suppressed | Final Count | Mean Conf | Time (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 640 | 0.15 | 25 | 164 | 82 | 82 | 56.1% | 266.6 |
| 640 | 0.20 | 25 | 164 | 82 | 82 | 56.1% | 306.2 |
| 640 | 0.25 | 25 | 166 | 91 | 75 | 55.4% | 345.6 |
| 960 | 0.15 | 20 | 156 | 80 | 76 | 53.5% | 313.2 |
| 960 | 0.20 | 20 | 156 | 80 | 76 | 53.5% | 343.3 |
| 960 | 0.25 | 24 | 176 | 105 | 71 | 54.5% | 454.3 |

*Visual note:* See `backend/results/phase4/classroom_01/diagnostic_tiles.png` and `diagnostic_fusion.png` — green boxes cover nearly every tablet-arm chair to the back wall, with 82 duplicate overlaps cleanly suppressed in red. One split-box artifact occurs on the closest foreground chair (backrest + seat).
