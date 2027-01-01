# ChairVision

**Intelligent Classroom Chair Detection and Counting System** — a university Digital Image Processing (DIP) course project comparing **original-image** vs. **DIP-enhanced-image** chair detection using **Flutter (GetX)**, **FastAPI**, **OpenCV/NumPy**, and **Ultralytics YOLO11n**.

> **Current Status:** Phases 1–7B complete (Environment, DIP Preprocessing, YOLO11n Detection, Tiling/Fusion/Profiles, FastAPI REST API, Flutter GetX Mobile App, Physical iPhone Integration, and Detection Accuracy Refinement). Next: Railway Cloud Deployment (Phase 8). See [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md), [docs/DETECTION_REFINEMENT.md](docs/DETECTION_REFINEMENT.md), and [docs/PHASE7B_TEST_RESULTS.md](docs/PHASE7B_TEST_RESULTS.md).

---

## Project Structure

```text
ChairVision/
├── backend/
│   ├── app/
│   │   ├── core/           # Config dataclasses, enums, typed exceptions
│   │   ├── schemas/        # Preprocessing, detection & comparison Pydantic models
│   │   ├── services/       # Preprocessing, Model, Detection & Comparison services
│   │   └── utils/          # Validation, quality, DIP, bboxes, counter, viz, eval
│   ├── scripts/
│   │   ├── generate_test_images.py      # Synthetic DIP test scenes
│   │   ├── test_preprocessing.py        # Phase 2 CLI runner
│   │   ├── download_classroom_images.py # Real classroom & negative photo collector
│   │   ├── test_detection.py            # Phase 3 detection & comparison CLI
│   │   ├── benchmark_detection.py       # CPU vs Apple MPS benchmark
│   │   └── calibrate_detection.py       # Staged exploratory calibration
│   ├── tests/              # Automated pytest suite (112 passing tests)
│   ├── test_images/
│   │   ├── classrooms/     # 18 real photos (gitignored) + sources/ground_truth JSON
│   │   └── negative/       # 5 no-chair photos (gitignored) + sources/ground_truth JSON
│   ├── results/            # Detection, benchmark, calibration outputs (gitignored)
│   ├── weights/            # Local YOLO11n weights (gitignored)
│   ├── .venv/              # Python 3.11 virtual environment (gitignored)
│   └── requirements.txt    # Verified pinned Python dependencies
├── mobile/                 # Flutter GetX app (`chairvision`, Phase 6 complete)
│   ├── lib/app/            # Config, theme, network, models, services, widgets, 14 views
│   ├── assets/preview/     # Opt-in Preview Mode fixture (disabled by default)
│   └── test/               # Unit & widget tests (14 passing)
├── docs/
│   ├── PROJECT_PLAN.md
│   ├── DIP_ALGORITHMS.md
│   ├── DETECTION_ALGORITHM.md
│   ├── DETECTION_TEST_RESULTS.md
│   ├── DATASET_SOURCES.md
│   ├── DETECTION_LIMITATIONS.md
│   ├── FLUTTER_API_CONTRACT.md
│   ├── FLUTTER_ARCHITECTURE.md
│   ├── FLUTTER_UI_GUIDE.md
│   ├── FLUTTER_TEST_RESULTS.md
│   ├── IOS_SETUP.md
│   ├── MOBILE_API_INTEGRATION.md
│   ├── IMAGE_PREPARATION.md
│   ├── DETECTION_REFINEMENT.md
│   ├── DUPLICATE_SUPPRESSION.md
│   └── PHASE7B_TEST_RESULTS.md
├── .gitignore
└── README.md
```

---

## Prerequisites (Verified on Apple Silicon M5)

- macOS 27.3 (`arm64`, Apple M5)
- Python 3.11 (`python@3.11` via Homebrew: `/opt/homebrew/bin/python3.11`)
- Flutter 3.50.2 (stable) & Dart 3.14.2
- Xcode 27.2 & CocoaPods 1.17.0
- Git 2.54.0

---

## Backend Setup (`backend/`)

1. **Create and activate the virtual environment (Python 3.11):**
   ```bash
   /opt/homebrew/bin/python3.11 -m venv backend/.venv
   source backend/.venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r backend/requirements.txt
   ```

3. **Verify imports and PyTorch CPU / Apple MPS availability:**
   ```bash
   python -c "import fastapi, uvicorn, multipart, cv2, numpy, PIL, ultralytics, torch, torchvision, pytest, httpx; print('mps_built:', torch.backends.mps.is_built(), 'mps_available:', torch.backends.mps.is_available())"
   ```

4. **Check dependency consistency:**
   ```bash
   pip check
   ```

5. **Download & smoke-test pretrained YOLO11n weights (gitignored):**
   ```bash
   mkdir -p backend/weights
   python -c "import numpy as np, torch; from ultralytics import YOLO; d = 'mps' if torch.backends.mps.is_available() else 'cpu'; m = YOLO('backend/weights/yolo11n.pt'); print({k: v for k, v in m.names.items() if v == 'chair'}); print(len(m.predict(np.zeros((640, 640, 3), dtype=np.uint8), device=d, verbose=False)[0].boxes))"
   ```

> **Note:** On Apple Silicon, PyTorch MPS is used when available, with automatic fallback to CPU. Railway deployment in Phase 5 will run on CPU.

---

## Mobile App Setup (`mobile/`)

1. **Fetch Flutter dependencies:**
   ```bash
   cd mobile
   flutter pub get
   ```

2. **Run static analysis and tests:**
   ```bash
   flutter analyze --no-fatal-infos
   flutter test
   ```

3. **Run on connected physical iPhone (same Wi-Fi as MacBook):**
   ```bash
   # Find MacBook LAN IP
   ipconfig getifaddr en0

   # Terminal 1: start FastAPI backend (include LAN IP in TRUSTED_HOSTS)
   cd backend && TRUSTED_HOSTS=localhost,127.0.0.1,192.168.100.224 .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000

   # Terminal 2: launch Flutter app pointing to MacBook LAN IP
   cd mobile && flutter run --dart-define=API_BASE_URL=http://192.168.100.224:8000

   # Optional: run with explicitly labeled Preview Mode enabled
   cd mobile && flutter run --dart-define=ENABLE_PREVIEW_MODE=true
   ```

---

## Running the Phase 2 DIP Preprocessing Pipeline

1. **Generate synthetic test images (for algorithm verification only):**
   ```bash
   cd backend
   .venv/bin/python scripts/generate_test_images.py
   ```

2. **Run a single image in a chosen mode (`original`, `balanced`, `low_light`, `adaptive`, or `all`):**
   ```bash
   cd backend
   .venv/bin/python scripts/test_preprocessing.py --image test_images/low_lighting.jpg --mode adaptive
   .venv/bin/python scripts/test_preprocessing.py --image test_images/low_lighting.jpg --mode all
   ```

3. **Run batch processing with JSON summary export:**
   ```bash
   cd backend
   .venv/bin/python scripts/test_preprocessing.py --batch-dir test_images --mode adaptive --output-dir results/batch_adaptive --summary-json results/batch_adaptive_summary.json
   ```

Outputs include `original.png`, `enhanced.png`, `grayscale.png`, `canny_edges.png`, `morphological_edges.png`, `comparison.png` (2×3 labeled grid with overlaid histograms), and `metrics.json`.

---

## Running the Phase 3 Chair Detection Engine

```bash
cd backend

# Single image with Original vs. DIP-Enhanced comparison
.venv/bin/python scripts/test_detection.py \
  --image test_images/classrooms/classroom_01.jpg \
  --mode adaptive --confidence 0.25 --iou 0.45 --imgsz 640 --device auto --compare

# Batch detection across downloaded classrooms
.venv/bin/python scripts/test_detection.py \
  --batch-dir test_images/classrooms --mode adaptive --compare

# Benchmark CPU vs Apple MPS (640 / 960 / 1280)
.venv/bin/python scripts/benchmark_detection.py

# Staged exploratory calibration
.venv/bin/python scripts/calibrate_detection.py
```

---

## Running Backend Tests

```bash
cd backend
PYTHONPATH=. .venv/bin/pytest -v
```

---

## Notes on Version Control

`.gitignore` excludes `backend/.venv/`, model weights (`*.pt`, `backend/weights/`), generated outputs/uploads, caches, build artifacts, and secret files (`.env`, keys, provisioning profiles). Do not commit model weights or credentials.
