# ChairVision — Project Plan & Architecture

ChairVision is an **Intelligent Classroom Chair Detection and Counting System** developed for a university Digital Image Processing (DIP) course. The system captures or uploads a classroom photograph, detects and counts chairs across varying designs/sizes/colors/orientations, renders numbered bounding boxes with confidence and processing time, and compares **original-image detection** against **DIP-enhanced-image detection**.

---

## 1. System Architecture

```mermaid
flowchart LR
    A["Flutter Mobile App (GetX)<br/>iPhone / Simulator"] -->|Multipart Image Upload| B["FastAPI Backend<br/>(Python)"]
    B --> C["Original Image Pipeline"]
    B --> D["DIP Enhancement Pipeline<br/>(OpenCV / NumPy)"]
    D --> E["YOLO11n Inference<br/>(Ultralytics / PyTorch)"]
    C --> E
    E --> F["Post-Processing<br/>(Chair class filter, NMS,<br/>Numbered Bounding Boxes)"]
    F -->|JSON counts, confidence,<br/>timing & annotated images| A
```

### Technology Stack
| Layer | Technology |
| --- | --- |
| Mobile Client | Flutter & Dart, GetX state management |
| Backend API | Python 3.11, FastAPI, Uvicorn, python-multipart |
| Image Processing (DIP) | OpenCV, NumPy, Pillow |
| Object Detection | Ultralytics YOLO11n (pretrained COCO model, class `chair` ID `56`) |
| Testing | pytest, httpx (backend); `flutter analyze` / `flutter test` (mobile) |
| Hosting (Later Phase) | Railway (CPU inference, stateless — no database required) |

### Key Design Decisions
- **Stateless API (No Database):** Each request processes an uploaded image in memory or ephemeral temp storage and returns detection metadata plus annotated images (or base64-encoded outputs).
- **Hardware Acceleration:** Local development on Apple Silicon M5 uses PyTorch MPS when available with automatic CPU fallback. Railway deployment runs on CPU.
- **Original vs. DIP Comparison:** The same YOLO11n model and confidence threshold are evaluated on both the raw image and a DIP-enhanced variant (e.g., illumination normalization, CLAHE, denoising, sharpening) to objectively compare detection count, confidence distribution, and runtime.
- **Repository Hygiene:** Model weights (`*.pt`), virtual environments, caches, generated outputs, and secrets are excluded from version control via `.gitignore`.

---

## 2. Planned Repository Structure

```text
ChairVision/
├── backend/
│   ├── app/                # FastAPI routes, DIP pipeline, YOLO detector (Phase 2+)
│   ├── tests/              # Automated backend tests (pytest + httpx)
│   ├── requirements.txt    # Verified compatible Python dependencies
│   └── .venv/              # Local Python virtual environment (gitignored)
├── mobile/                 # Flutter app (`chairvision`, GetX in Phase 3+)
├── docs/
│   └── PROJECT_PLAN.md     # Architecture and phased roadmap
├── .gitignore
└── README.md
```

---

## 3. Development Phases

### Phase 1 — Environment Setup (Complete)
- Verify macOS, Apple Silicon, Python, Flutter, Dart, Xcode, CocoaPods, and Git toolchain.
- Create clean `backend/`, `mobile/`, and `docs/` directory layout.
- Set up `backend/.venv` with Python 3.11 and install verified dependencies.
- Verify PyTorch CPU & Apple MPS availability.
- Download/load pretrained YOLO11n, verify COCO `chair` class, and run a basic inference smoke test.
- Initialize Flutter project `chairvision` inside `mobile/` and run `flutter analyze`.
- Configure Git, `.gitignore`, `backend/requirements.txt`, `README.md`, and `docs/PROJECT_PLAN.md`.

### Phase 2 — Modular DIP Preprocessing Pipeline (Complete)
- Safe image validation (`JPEG`, `PNG`, `WEBP`, <=15 MB, <=25 MP pre-decode checks, EXIF orientation, channel/alpha normalization).
- Measurable heuristic image quality analysis (luminance, exposure clipping, contrast, Laplacian variance sharpness, Immerkær L1/MAD + impulse noise, recommendations).
- Reusable DIP algorithms: aspect-ratio-preserving resize, Gaussian denoise, bilateral filter, LAB-channel CLAHE, adaptive gamma correction, thresholded unsharp masking, Canny edges, directional morphological opening & closing, grayscale/LAB histograms.
- Unified `PreprocessingService` with four modes (`ORIGINAL`, `BALANCED`, `LOW_LIGHT`, `ADAPTIVE`), exact coordinate mapping, per-algorithm timings, and JSON metadata.
- Synthetic test image generator, CLI comparison script (2×3 grid + JSON export), 46 passing `pytest` tests, and `docs/DIP_ALGORITHMS.md`.

### Phase 3 — Automatic Image Collection, YOLO11n Detection, Visualization & Calibration (Complete)
- Automatically collected 18 real classroom/chair photos and 5 negative (no-chair) photos with `sources.json`, `ground_truth.json` (unverified), and contact sheets.
- Implemented thread-safe `ModelService` (MPS with controlled CPU fallback, warm-up, separate cold/warm timing, chair class verification).
- Implemented validated `DetectionConfig`, `bounding_boxes.py`, `chair_counter.py`, `visualization.py`, `DetectionService`, `ComparisonService` (with `--same-size` ablation), and `evaluation.py` (counting + IoU>=0.50 box metrics).
- Built CLI tools: `download_classroom_images.py`, `test_detection.py`, `benchmark_detection.py`, `calibrate_detection.py`.
- Verified **73/73 passing pytest tests** (all 46 Phase 2 regressions + 27 new Phase 3 tests).
- Benchmarked CPU vs Apple M5 MPS at `640`, `960`, `1280`, ran staged calibration, and documented findings in `DETECTION_ALGORITHM.md`, `DETECTION_TEST_RESULTS.md`, `DATASET_SOURCES.md`, and `DETECTION_LIMITATIONS.md`.

### Phase 4 — Detection Quality, Tiling, Fusion & Intelligent Profiles (Complete)
- Audited Phase 3 codebase and all 73 existing tests; performed independent visual dataset audit and created `test_images/evaluation/annotations.json` (6 verified, 17 honestly unverified, 11 calibration / 12 holdout, zero cross-split near-duplicates).
- Implemented `TiledDetectionService` (native-resolution overlapping tiles, flush borders, safety limits, sequential RAM-friendly inference, IoU + boundary-containment Global+Tiled fusion).
- Implemented `ProfileDetectionService` (`FAST`, `BALANCED`, `HIGH_ACCURACY`, `AUTO` with bounded escalation that never escalates blindly on zero detections).
- Added separate diagnostic visualizations (`draw_tile_grid_diagnostic`, `draw_fusion_diagnostic`, `draw_ground_truth_overlay`).
- Verified **85/85 passing pytest tests** (73 regressions + 12 new Phase 4 tests).
- Executed full 23-image comparison, native vs. resized tiling ablation (`82` vs. `54` on `classroom_01.jpg`), calibration-only sweeps, negative matrix, and CPU/MPS + RSS benchmarks.
- Documented in `ACCURACY_EVALUATION.md`, `TILED_INFERENCE.md`, `DETECTION_PROFILES.md`, `PHASE4_TEST_RESULTS.md`, and `PERFORMANCE_BENCHMARKS.md`.

### Phase 5 — FastAPI Backend Development (Complete)
- Modular FastAPI app (`app/main.py`, `app/api/routes/*`, `app/core/{settings,lifespan,concurrency,rate_limiter,error_handlers,middleware,logging_config}.py`, `app/services/api_detection_service.py`, `app/utils/{image_encoding,upload_utils}.py`).
- Endpoints: `/`, `/health`, `/health/live`, `/health/ready`, `/api/v1/capabilities`, `/api/v1/detect`, `/api/v1/compare` (locked strategy), `/api/v1/preprocess` (no YOLO), `/docs`, `/redoc`, `/openapi.json`.
- Bounded single-worker inference concurrency (cancellation-safe slot retention), bounded in-memory rate limiter (`30/min`), streaming 15 MB upload guard, metadata-stripping Base64 JPEG/PNG encoder, structured JSON logging, and uniform error envelope.
- Verified **97/97 passing pytest tests** (85 regressions + 12 new API tests) plus live HTTP integration tests and benchmarks.
- Documented in `API_ARCHITECTURE.md`, `API_REFERENCE.md`, `API_TEST_RESULTS.md`, `API_SECURITY.md`, `API_PERFORMANCE.md`, `FLUTTER_API_CONTRACT.md`, and `LOCAL_BACKEND_SETUP.md`.

### Phase 6 — Premium Flutter UI, Camera & Gallery Integration (GetX) (Complete)
- Built modular GetX architecture (`mobile/lib/app/`) matching Phase 5 FastAPI schemas verbatim, with no database, no Firebase, and no authentication.
- Implemented Material 3 emerald-green Light/Dark/System theme, original ChairVision vector emblem and generated iOS/Android app icons, and opt-in Preview Mode (`assets/preview/`, disabled by default).
- Implemented camera capture (`camera`), native gallery picker (`image_picker`), magic-byte detection and native HEIC/HEIF/MPO→JPEG conversion preserving native resolution (`flutter_image_compress`), interactive `BoxFit.contain` bounding-box viewer, DIP Analysis Lab (`fl_chart`), Original vs. Enhanced Comparison, export/share (`gal`, `share_plus`), and `SharedPreferences` lightweight settings.
- Verified formatting, `flutter analyze` (0 errors, 0 warnings), **14/14 passing Flutter unit & widget tests**, and iOS build check; documented in `FLUTTER_ARCHITECTURE.md`, `FLUTTER_UI_GUIDE.md`, `FLUTTER_TEST_RESULTS.md`, `IOS_SETUP.md`, `MOBILE_API_INTEGRATION.md`, and `IMAGE_PREPARATION.md`.

### Phase 7 — Physical-Device End-to-End Verification (Complete)
- Physical iPhone 13 integration verified against local FastAPI backend (`TRUSTED_HOSTS` configured for LAN access).

### Phase 7B — Detection Accuracy Refinement (Complete)
- Audited existing pipeline, ran controlled baseline sweeps & fusion ablations (rejected Soft-NMS & raw WBF for overcounting).
- Implemented multi-signal duplicate suppression (`IoU`, `IoS`, normalized center distance, area/aspect similarity), unmatched low-confidence tile FP guard (`0.35` / `0.42`, explicit `global_pass_ran=True`), and scene-aware `AUTO` escalation (fixing the `>= 8` bug and eliminating duplicate `global/640` inference).
- Reduced `FUSED` verified MAE `0.500 → 0.167` (`-66.7%`) and negative FPs `3 → 1` (`4 → 1` at `conf=0.15`); `AUTO` verified MAE `0.000` (`6/6`).
- Verified **112/112 passing backend pytest tests** (`97` existing + `15` new Phase 7B regression tests); zero breaking API changes; Flutter rebuild not required.
- Documented in `DETECTION_REFINEMENT.md`, `DUPLICATE_SUPPRESSION.md`, `PHASE7B_TEST_RESULTS.md`, `ACCURACY_EVALUATION.md`, `DETECTION_PROFILES.md`, and `PERFORMANCE_BENCHMARKS.md`.

### Phase 8 — Railway Cloud Deployment (Next)
- Containerize backend with CPU-only PyTorch wheels, configure env vars and HTTPS endpoint.

### Phase 9 — Live University Testing on iPhone
- Test directly on campus using iPhone camera against the deployed cloud backend (no MacBook required).

### Phase 10 — Final Optimization, Report & Presentation
- Final performance polish, academic DIP course report, and demo preparation.
