# ChairVision — Phase 5 Live HTTP Test Results

Measured against live `uvicorn app.main:app --host 127.0.0.1 --port 8000` on Apple Silicon M5 (`device=mps`, `profile=auto`, `mode=adaptive`, `conf=0.25`, `iou=0.45`).

## Live `/api/v1/detect` Results (10 Real Test Images)
| Image | Status | Chairs | Strategy / `imgsz` | Tiles | Device | Total (ms) | Payload (KB) | Direct Phase 4 Match? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `classroom_01.jpg` | 200 | 82 | `fused / 640` | 25 | `mps` | 1950.2 | 735.3 | Exact match (82) |
| `classroom_02.jpg` | 200 | 27 | `global / 960` | 0 | `mps` | 975.8 | 380.5 | Exact match (27) |
| `classroom_03.jpg` | 200 | 14 | `global / 640` | 0 | `mps` | 159.5 | 166.2 | Exact match (14) |
| `classroom_10.jpg` | 200 | 16 | `global / 960` | 0 | `mps` | 184.9 | 190.0 | Exact match (16) |
| `classroom_14.jpg` | 200 | 2 | `global / 640` | 0 | `mps` | 131.1 | 268.0 | Exact match (2, GT=2) |
| `negative_01.jpg` | 200 | 0 | `global / 640` | 0 | `mps` | 177.0 | 199.7 | Exact match (0, GT=0) |
| `negative_02.jpg` | 200 | 0 | `global / 640` | 0 | `mps` | 106.9 | 255.7 | Exact match (0, GT=0) |
| `negative_03.jpg` | 200 | 0 | `global / 640` | 0 | `mps` | 185.1 | 125.5 | Exact match (0, GT=0) |
| `negative_04.jpg` | 200 | 0 | `global / 640` | 0 | `mps` | 192.9 | 266.3 | Exact match (0, GT=0) |
| `negative_05.jpg` | 200 | 0 | `global / 640` | 0 | `mps` | 100.6 | 205.4 | Exact match (0, GT=0) |

## Other Live Endpoint Checks
- `GET /`, `/health`, `/health/live`, `/health/ready`, `/api/v1/capabilities`, `/openapi.json`, `/docs` → all **`200`** (`device=mps`, `chair_class_id=56`).
- `POST /api/v1/compare` (`classroom_10.jpg`, `same_size=true`) → `200`, locked **`global/960`**, `orig=16` (`60.8%`) → `enh=16` (`63.9%`).
- `POST /api/v1/preprocess` (`classroom_10.jpg`, `mode=low_light`, `output_format=png`) → `200`, `['adaptive_gamma', 'clahe_lab']`, `mime=image/png`.
- Error checks: empty → `400`, corrupt → `400`, invalid confidence → `422`, invalid profile → `422`, rate limit (#31 req/min) → **`429 RATE_LIMIT_EXCEEDED`**.
