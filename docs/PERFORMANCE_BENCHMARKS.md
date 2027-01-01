# ChairVision — Performance Benchmarks (Updated Phase 7B)

Measured on Apple Silicon M5 (macOS 27.3, 16 GB RAM, Python 3.11.18, `YOLO11n` warm inference) via [`phase7b_verify.py`](../backend/scripts/phase7b_verify.py). Local MPS timings do **not** represent future Railway CPU container latency.

---

## MPS vs. CPU Profile Benchmark (`conf=0.25`, `iou=0.45`, `mode=original`)

| Device | Scene (File) | Profile | Strategy / `imgsz` | Tiles | Count | Suppressed | Inf ms | Total ms | Peak RSS MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mps` | Small (`classroom_04.webp`) | `fast` | `global / 640` | `0` | `9` | `0` | `18.7` | `19.9` | `2343.9` |
| `mps` | Small (`classroom_04.webp`) | `balanced` | `global / 960` | `0` | `10` | `0` | `29.6` | `30.5` | `2343.9` |
| `mps` | Small (`classroom_04.webp`) | `auto` | `global / 960` | `0` | `10` | `0` | `20.1` | `47.0` | `2344.0` |
| `mps` | Small (`classroom_04.webp`) | `high_accuracy` | `fused / 640` | `2` | `11` | `13` | `22.7` | `25.4` | `2344.0` |
| `mps` | High-res dense (`classroom_01.jpg`) | `fast` | `global / 640` | `0` | `24` | `0` | `7.1` | `9.9` | `2344.1` |
| `mps` | High-res dense (`classroom_01.jpg`) | `balanced` | `global / 960` | `0` | `45` | `0` | `13.6` | `16.0` | `2344.2` |
| `mps` | High-res dense (`classroom_01.jpg`) | `auto` | `fused / 640` | `25` | `73` | `91` | `215.8` | `387.5` | `2437.2` |
| `mps` | High-res dense (`classroom_01.jpg`) | `high_accuracy` | `fused / 640` | `25` | `73` | `91` | `333.9` | `373.2` | `2437.3` |
| `mps` | Overlapping (`classroom_13.jpg`) | `balanced` | `global / 960` | `0` | `10` | `0` | `21.5` | `22.4` | `2437.3` |
| `mps` | Overlapping (`classroom_13.jpg`) | `high_accuracy` | `fused / 640` | `4` | `11` | `37` | `73.8` | `80.3` | `2437.3` |
| `mps` | Negative (`negative_01.jpg`) | `auto` | `global / 640` | `0` | `0` | `0` | `17.7` | `24.2` | `2483.0` |
| `mps` | Negative (`negative_01.jpg`) | `high_accuracy` | `fused / 640` | `4` | `1` | `7` | `64.8` | `68.5` | `2483.0` |
| `cpu` | Small (`classroom_04.webp`) | `fast` | `global / 640` | `0` | `9` | `0` | `20.8` | `21.1` | `2499.5` |
| `cpu` | Small (`classroom_04.webp`) | `balanced` | `global / 960` | `0` | `10` | `0` | `38.4` | `38.7` | `2499.5` |
| `cpu` | Small (`classroom_04.webp`) | `auto` | `global / 960` | `0` | `10` | `0` | `38.4` | `62.7` | `2499.6` |
| `cpu` | High-res dense (`classroom_01.jpg`) | `fast` | `global / 640` | `0` | `24` | `0` | `21.6` | `23.4` | `2502.5` |
| `cpu` | High-res dense (`classroom_01.jpg`) | `balanced` | `global / 960` | `0` | `45` | `0` | `44.0` | `46.0` | `2502.6` |
| `cpu` | High-res dense (`classroom_01.jpg`) | `auto` | `fused / 640` | `25` | `73` | `91` | `693.1` | `872.3` | `2503.8` |
| `cpu` | High-res dense (`classroom_01.jpg`) | `high_accuracy` | `fused / 640` | `25` | `73` | `91` | `714.1` | `743.5` | `2503.8` |
| `cpu` | Overlapping (`classroom_13.jpg`) | `high_accuracy` | `fused / 640` | `4` | `11` | `37` | `137.6` | `140.7` | `2503.9` |
| `cpu` | Negative (`negative_01.jpg`) | `auto` | `global / 640` | `0` | `0` | `0` | `20.1` | `27.2` | `2503.9` |
| `cpu` | Negative (`negative_01.jpg`) | `high_accuracy` | `fused / 640` | `4` | `1` | `7` | `130.7` | `131.6` | `2507.8` |

---

## Key Takeaways for Phase 8 (Railway CPU)

- **Fusion overhead:** `< 1 ms` per image — negligible compared to inference.
- **CPU `global/960` (`balanced`):** `~38–45 ms` — excellent latency/detail trade-off for cloud CPU deployment.
- **CPU `25`-tile `fused` (12 MP):** `~714–872 ms` — well within timeout budgets, though keeping `max_tiles=25` and sequential processing prevents memory spikes.
- **Memory note:** `peak_rss_mb` (~`2.34–2.51 GB`) reflects the single benchmark script holding all 23 preloaded decoded images + PyTorch MPS/CPU allocators simultaneously; Phase 5 single-request uvicorn server measured `~1.61 GB` peak RSS.
