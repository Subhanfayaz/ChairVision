# ChairVision — Detection Profiles (Updated Phase 7B)

All four API profile identifiers remain 100% backward-compatible with FastAPI and the Flutter app.

| Profile | Strategy | Default `imgsz` | Best For | Key Phase 7B Behavior |
| --- | --- | --- | --- | --- |
| `fast` | Global | `640` | Simple low-density scenes, lowest latency | Unchanged lightweight global pass |
| `balanced` | Global | `960` | General-purpose classroom counting | Stronger background recall than `640` without tile context loss |
| `high_accuracy` | Fused (`global` + overlapping `640` tiles, `20%` overlap) | `640` (`1280` if image ≤ `640`) | Dense high-res classrooms with small/distant chairs | Multi-signal offset suppression + unmatched low-conf tile FP guard (`0.35` / `0.42`, `global_pass_ran=True`) |
| `auto` | Scene-aware bounded escalation (`max_escalations=1`) | Starts `640` | Default mobile experience | Fixes `>= 8` bug, escalates high-res small/low-conf/overlapping scenes to `960`, high-res dense/small to refined `fused`, skips escalation on `0` detections, reuses `probe_out` |

---

## Refined `AUTO` Decision Rules (`backend/app/services/profile_service.py`)

Configured via `AutoProfileThresholds` in [`config.py`](../backend/app/core/config.py):

1. **`probe_count == 0`:** Keep `global/640` (reuse `probe_out`, single inference — never assumes an empty scene contains chairs).
2. **`longest >= 1600` AND (`probe_count >= 16` OR (`probe_count >= 10` AND `small_box_ratio >= 0.25`)):** Escalate to **Refined `FUSED` (`tile_size=640`, `overlap=0.20`)**.
3. **Escalate to `GLOBAL 960`** if any holds:
   - `probe_count >= 8` *(fixed: now applies regardless of image width/brightness)*
   - `longest >= 1600` AND (`low_conf_ratio >= 0.35` OR `small_box_ratio >= 0.20` OR `overlap_pairs >= 1`)
   - `mean_luminance < 85.0` AND `probe_count >= 2`
4. **Otherwise:** Keep `global/640` (reuse `probe_out`, **0 extra inference calls** even when `annotate=True`).

---

## Recommended Mobile Testing Settings (Retesting Phase 7B)

- **Default:** `profile=auto`, `confidence=0.25`, `iou=0.45`, `mode=original` (fastest) or `adaptive` (DIP demo).
- **Dense rooms / fine detail:** `profile=high_accuracy`, **`confidence=0.25`** (avoid `0.15` for counting unless inspecting recall).
- **General single-pass comparison:** `profile=balanced` (`global_960`), `confidence=0.25`, `iou=0.45`.
