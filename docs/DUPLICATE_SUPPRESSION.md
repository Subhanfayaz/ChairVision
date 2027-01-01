# ChairVision — Duplicate Suppression & Fusion Methodology (Phase 7B)

## 1. Geometric Similarity Metrics (`backend/app/utils/bounding_boxes.py`)

For two bounding boxes $A = (x_{1a}, y_{1a}, x_{2a}, y_{2a})$ and $B = (x_{1b}, y_{1b}, x_{2b}, y_{2b})$:

- **Intersection over Union (IoU):**
  $$\mathrm{IoU}(A, B) = \frac{\mathrm{area}(A \cap B)}{\mathrm{area}(A \cup B)}$$
- **Intersection over Smaller Area (IoS / Containment):**
  $$\mathrm{IoS}(A, B) = \frac{\mathrm{area}(A \cap B)}{\min(\mathrm{area}(A), \mathrm{area}(B))}$$
- **Normalized Center Distance:**
  $$d_{\text{norm}}(A, B) = \frac{\sqrt{(c_{xa} - c_{xb})^2 + (c_{ya} - c_{yb})^2}}{\max\left(\sqrt{\mathrm{diag}(A) \cdot \mathrm{diag}(B)}, 1\right)}$$
- **Area Ratio & Aspect Similarity:**
  $$r_{\text{area}}(A, B) = \frac{\min(\mathrm{area}(A), \mathrm{area}(B))}{\max(\mathrm{area}(A), \mathrm{area}(B))}, \qquad r_{\text{aspect}}(A, B) = \frac{\min(\mathrm{ar}_A, \mathrm{ar}_B)}{\max(\mathrm{ar}_A, \mathrm{ar}_B)}$$
  where $\mathrm{ar} = w / h$.

---

## 2. Fusion Algorithm (`fuse_and_suppress_duplicates`)

No transitive merging is allowed: each candidate $c$ is compared strictly against already-kept detections $k$.

1. **Unmatched Low-Confidence Tile Guard (`FUSED` mode only, gated by `global_pass_ran=True`):**
   - A tile detection $c$ is *corroborated* if $\exists\, g \in \mathcal{G}$ with $\mathrm{IoU}(c, g) \ge 0.20$.
   - If **not** corroborated:
     - Interior tile box requires $\mathrm{conf}(c) \ge 0.35$ (else suppressed as `unmatched_tile_low_conf`).
     - Internal-edge-touching box requires $\mathrm{conf}(c) \ge 0.42$ (else suppressed as `unmatched_edge_low_conf`).
   - Legitimate unmatched small/distant chairs inside tiles with sufficient confidence **are retained**.
2. **Deterministic Priority Ordering:**
   `(not touches_internal_edge, -confidence, -area, x1, y1, x2, y2)`.
   Interior full-context detections always precede truncated internal-edge boxes of the same object.
3. **Conservative Duplicate Suppression Rules:**
   - **Rule A (`iou_dup`):** $\mathrm{IoU}(c, k) \ge 0.50$.
   - **Rule B (`boundary_fragment` / `containment_dup`):** $\mathrm{area}(c) < 0.90 \cdot \mathrm{area}(k)$ AND $\mathrm{IoS}(c, k) \ge 0.85$ AND ($c$ touches an internal tile edge OR $\mathrm{conf}(c) < \mathrm{conf}(k)$).
   - **Rule C (`cross_source_offset_dup`):** Distinct origin (different `source` or `tile_index`) AND $\mathrm{IoU}(c, k) \ge 0.38$ AND $r_{\text{area}} \ge 0.50$ AND $r_{\text{aspect}} \ge 0.55$ AND $d_{\text{norm}} \le 0.22$.

---

## 3. Experimental Comparison of Alternatives (23 Real Images, Cached Raw Detections)

| Method (`conf=0.25`) | Verified MAE (6) | Neg FPs (5) | Surviving `IoU≥0.40` | Surviving `IoS≥0.85` | `c14` (GT=2) | `neg01` (GT=0) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline Greedy (Phase 4) | `0.500` | `3` | `17` | `13` | `2` | `3` | Replaced |
| Soft-NMS (Gaussian, $\sigma=0.5$) | `1.167` | `3` | `34` | `107` | `6` | `3` | **Rejected** (severe overcount) |
| WBF (Conservative, `iou=0.50`) | `1.167` | `3` | `48` | `131` | `6` | `3` | **Rejected** (nested clusters) |
| Refined (`edge_pen=0.08`, guard `0.35/0.42`) | `0.167` | `1` | `12` | `16` | `2` | `1` | Inferior to interior-first |
| **Refined Interior-First + Guard `0.35/0.42`** | **`0.167`** | **`1`** | **`10`** | **`7`** | **`2`** | **`1`** | **Selected** |

Why **interior-first** beat `edge_pen=0.08`: zoomed partial chair backs touching internal tile edges sometimes score artificially high confidence, winning over full interior boxes and leaving nested fragments (`IoS ≥ 0.85`: `16` vs `7`).
