# ChairVision — Phase 5 HTTP API Performance Benchmarks

Measured against live single-worker `uvicorn app.main:app` on Apple Silicon M5 (`16 GB RAM`, `device=mps`, `repeats=3`, warm-up included) using `classroom_01.jpg` (`4032×3024`, 12.2 MP).

> [!WARNING]
> **Local macOS M5 HTTP benchmarks do NOT represent Linux CPU Railway cloud latency.** Profile again inside the deployed Railway container in Phase 8.

Source: [api_benchmark_results.json](file:///Users/subhanfayaz/Development/ChairVision/backend/results/api_benchmarks/api_benchmark_results.json)

| Case | Endpoint | HTTP Avg (ms) | Server Avg (ms) | Inference Avg (ms) | Encoding Avg (ms) | Payload (KB) |
| --- | --- | --- | --- | --- | --- | --- |
| `detect_fast_img` | `/api/v1/detect` | 1490.5 | 1479.8 | 18.9 | 63.3 | 648.6 |
| `detect_fast_noimg` | `/api/v1/detect` | 1354.7 | 1344.7 | 19.1 | 0.0 | **10.2** |
| `detect_balanced_img` | `/api/v1/detect` | 1579.8 | 1569.0 | 186.0 | 62.8 | 683.9 |
| `detect_high_acc_img` | `/api/v1/detect` | 1651.3 | 1640.3 | 217.5 | 62.9 | 736.6 |
| `detect_auto_img` | `/api/v1/detect` | 1773.9 | 1763.1 | 204.7 | 63.1 | 735.2 |
| `compare_auto_img` | `/api/v1/compare` | 1242.2 | 1230.5 | 25.1 | 27.9 | 1440.4 |

## Memory & Bottleneck Observations
- **Live Uvicorn server RSS after benchmark suite:** **`1,607.2 MB`** (vs. `2,921.3 MB` peak in Phase 4 batch script).
- **Primary latency bottleneck identified:** On `4032×3024` (12 MP) uploads, `run_detect` runs Phase 2 preprocessing (`histograms + Canny + morphological edges + bilateral filter`) at full native resolution (`~1.3 s`), even though YOLO inference itself takes only `~19 ms` (`fast`) to `~218 ms` (`high_accuracy`). Notice `compare_auto_img` (which resized to `1280×960` under `same_size=true`) completed faster (`1,242 ms`) than `detect_fast_img` (`1,491 ms`)!
- **Future optimization (Phase 8):** Add a lightweight `include_analysis_maps=False` fast path inside `PreprocessingService` for `/api/v1/detect` so 12 MP uploads skip unused Canny/morphological/histogram passes unless `/api/v1/preprocess` requests them.
