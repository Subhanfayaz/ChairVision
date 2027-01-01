# ChairVision — Phase 4 Experiment & Calibration Results

## 1. Per-Image Strategy Comparison (All 23 Images)
Source: [comparison_summary.csv](file:///Users/subhanfayaz/Development/ChairVision/backend/results/phase4/comparison_summary.csv)

| Image | Split | Dim | GT | B640 | G960 | G1280 | T640 | F640 (sup) | AUTO (strategy/imgsz) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `classroom_01.jpg` | cal | 4032×3024 | ? | 22 | 45 | 52 | 76 | **82** (82) | **82** (`fused/640`) |
| `classroom_02.jpg` | hold | 2074×1234 | ? | 19 | 27 | 39 | 51 | 46 (108) | 27 (`global/960`) |
| `classroom_03.jpg` | hold | 800×498 | ? | 14 | 29 | 37 | 27 | 27 (34) | 14 (`global/640`) |
| `classroom_04.webp` | cal | 720×480 | ? | 9 | 10 | 12 | 10 | 12 (12) | 9 (`global/640`) |
| `classroom_05.jpg` | cal | 1024×640 | ? | 2 | 2 | 3 | 2 | 2 (2) | 2 (`global/640`) |
| `classroom_06.jpg` | cal | 1024×525 | ? | 0 | 0 | 0 | 0 | 0 (0) | 0 (`global/640`) |
| `classroom_07.jpg` | hold | 1023×620 | ? | 20 | 25 | 28 | 22 | 22 (25) | 25 (`global/960`) |
| `classroom_08.jpg` | hold | 1024×512 | ? | 0 | 0 | 0 | 0 | 0 (0) | 0 (`global/640`) |
| `classroom_10.jpg` | cal | 1024×576 | ? | 15 | 16 | 17 | 17 | 17 (20) | 16 (`global/960`) |
| `classroom_11.jpg` | hold | 1024×576 | ? | 11 | 15 | 16 | 23 | 23 (18) | 15 (`global/960`) |
| `classroom_12.jpg` | hold | 1024×683 | ? | 0 | 0 | 0 | 0 | 0 (0) | 0 (`global/640`) |
| `classroom_13.jpg` | cal | 1024×768 | ? | 11 | 10 | 10 | 12 | 12 (36) | 10 (`global/960`) |
| `classroom_14.jpg` | hold | 1024×768 | **2** | **2** | **2** | **2** | **2** | **2** (8) | **2** (`global/640`) |
| `classroom_16.jpg` | cal | 1024×768 | ? | 16 | 18 | 18 | 21 | 20 (53) | 18 (`global/960`) |
| `classroom_17.jpg` | hold | 1024×682 | ? | 6 | 4 | 3 | 4 | 5 (16) | 6 (`global/640`) |
| `classroom_18.jpg` | cal | 1023×682 | ? | 0 | 0 | 0 | 0 | 0 (0) | 0 (`global/640`) |
| `classroom_19.jpg` | hold | 682×1023 | ? | 0 | 1 | 0 | 0 | 0 (0) | 0 (`global/640`) |
| `classroom_20.jpg` | cal | 1024×768 | ? | 0 | 0 | 0 | 0 | 0 (0) | 0 (`global/640`) |
| `negative_01.jpg` | cal | 650×1023 | **0** | **0** | 1 | 2 | 3 | 3 (5) | **0** (`global/640`) |
| `negative_02.jpg` | hold | 1024×576 | **0** | **0** | **0** | **0** | **0** | **0** (0) | **0** (`global/640`) |
| `negative_03.jpg` | cal | 769×1024 | **0** | **0** | **0** | **0** | **0** | **0** (0) | **0** (`global/640`) |
| `negative_04.jpg` | hold | 683×1024 | **0** | **0** | **0** | **0** | **0** | **0** (0) | **0** (`global/640`) |
| `negative_05.jpg` | hold | 1023×664 | **0** | **0** | **0** | **0** | **0** | **0** (0) | **0** (`global/640`) |

## 2. Calibration-Only Sweeps (`classroom_01`, `classroom_10`, `classroom_13`, `imgsz=960`)
### Confidence Sweep (`iou=0.45`)
| `conf` | Avg Count | Avg Mean Conf |
| --- | --- | --- |
| `0.15` | 29.33 | 51.9% |
| `0.20` | 27.67 | 54.5% |
| **`0.25`** | 23.67 | 57.1% |
| `0.30` | 20.33 | 58.6% |
| `0.35` | 17.67 | 61.2% |
| `0.45` | 13.33 | 65.6% |

### NMS IoU Sweep (`conf=0.25`)
| `iou` | Avg Count | Avg Mean Conf |
| --- | --- | --- |
| `0.40` | 23.67 | 57.1% |
| **`0.45`** | 23.67 | 57.1% |
| `0.50` | 24.67 | 56.5% |
| `0.55` | 24.67 | 56.5% |
| `0.60` | 25.00 | 55.3% |

## 3. YOLO11s Evaluation Decision
**Not downloaded during Phase 4.** Reasons:
- `yolo11n.pt` (5.4 MB) already detects nearly every chair in dense `classroom_01.jpg` via native-res fused tiling (`82` detections).
- `yolo11s.pt` (~19 MB, ~3× FLOPs) would noticeably increase Railway CPU latency and RAM footprint.
- Before considering `yolo11s` download (with user approval), we recommend establishing a larger verified ground-truth classroom set (Phase 9 iPhone campus photos!).
