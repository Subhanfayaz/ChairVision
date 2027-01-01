# ChairVision — Flutter UI & Design Guide (Phase 6)

## 1. Visual Identity & Theme System

ChairVision uses a clean, modern **Material 3** design centered around **emerald green**, evoking precision computer vision tooling while remaining approachable for university demonstrations.

- **Display Name:** ChairVision
- **Tagline:** *See. Detect. Count.*
- **App Icon:** Programmatically generated emerald-green icon featuring a minimalist chair silhouette framed by computer vision scanning corner brackets (all iOS `AppIcon.appiconset` sizes and Android `mipmap-*` densities populated).

| Token | Light Theme | Dark Theme |
| --- | --- | --- |
| Background | `#F5F8F7` | `#0B1411` |
| Surface / Card | `#FFFFFF` | `#15231D` |
| Primary Accent | `#087F5B` | `#49DFAA` |
| Primary Text | `#10231C` | `#F3F8F5` |
| Secondary Text | `#64756D` | `#A3B7B0` |

Semantic colors are used consistently for **success** (connected / valid), **amber** (warnings / zero-chair guidance), **red** (errors / offline), and **blue** (informational notes). The app supports **System**, **Light**, and **Dark** modes switched immediately from Settings via `Get.changeThemeMode`.

---

## 2. Screen Inventory

1. **Splash (`SplashView`):** Original `ChairVisionLogo` emblem, name, tagline, subtle scanning animation, local settings load, and bounded-timeout backend health check (never blocks startup offline).
2. **Main Shell (`MainShellView`):** 4-tab bottom navigation — **Home**, **Scan**, **Analysis**, **Settings** — preserving tab state via `IndexedStack` / controlled switching.
3. **Home (`HomeView`):** Logo, backend status badge (`Checking`, `Connected`, `Disconnected`, `Model unavailable`), hero section (*"Scan your classroom."*), primary camera capture button, secondary gallery button, active profile summary, quick DIP action, current session card (or honest empty state), and optional Preview Mode trigger when enabled.
4. **Camera (`CameraView`):** Live rear camera preview (preferred), close button, flash cycle, camera switch, subtle framing brackets, capture button, gallery shortcut, steady-framing guidance, lifecycle pause/resume, and clear permission-denied recovery UI. Does **not** run live video YOLO inference.
5. **Image Preview (`ImagePreviewView`):** Zoomable photograph preview, actual detected format, dimensions, file size, EXIF/HEIC preparation feedback, limit/backend warnings, Retake/Replace/Settings actions, and primary **Analyze Chairs** button.
6. **Detection Config (`DetectionConfigView`):** Four selectable profile cards (**Auto**, **Fast**, **Balanced**, **High Accuracy**), four DIP mode chips (**Original**, **Balanced**, **Low Light**, **Adaptive**), expandable advanced controls (confidence threshold, NMS IoU threshold, include enhanced/diagnostic images, output format), reset-to-defaults, and local persistence.
7. **Processing (`ProcessingView`):** Actual Dio upload progress percentage during transfer, indeterminate server-inference state afterward, duplicate-request guard, and cancel button wired to Dio `CancelToken`.
8. **Results (`ResultsView`):** Hero chair count, segmented **Detected / Interactive / Original** viewer toggle, confidence & timing metric cards, strategy/tile/device metadata, warnings banner, zero-chair guidance (never assumes every photo contains chairs), export actions (Save to Gallery, Share), and shortcuts to Details, DIP Analysis, and Original vs. Enhanced Comparison.
9. **Interactive Bounding-Box Viewer (`InteractiveBboxViewer`):** Uses `BoxFit.contain` math (`CoordinateMapper`) to draw numbered boxes and confidence labels precisely over the **EXIF-normalized original photograph** (never over the backend banner image), supporting pinch-zoom, pan, reset, and tap-to-select.
10. **Detection Details (`DetectionDetailsView`):** Sortable lazy list of individual detections (`chair_01`, confidence, pixel bbox, normalized bbox, width×height, center coordinates).
11. **Full-Screen Image Viewer (`ImageViewerView`):** Pinch-zoom/pan inspection for annotated, enhanced, original, or diagnostic images.
12. **Original vs. Enhanced Comparison (`ComparisonView`):** Calls `POST /api/v1/compare` with locked strategy; displays side-by-side counts, count difference, confidence distributions, before/after quality metrics, applied DIP algorithms, and an explicit note that count/confidence differences are **not** accuracy metrics.
13. **DIP Analysis Lab (`DipAnalysisView`):** Calls `POST /api/v1/preprocess` (no YOLO); mode selector chips, **Enhanced / Original / Grayscale / Canny / Morphological** tabs, `fl_chart` grayscale histogram comparison, before/after quality metric table, and brief algorithm explanations.
14. **Settings (`SettingsView`):** Theme mode selector, default detection profile shortcut, backend Base URL editor with validation & reset to build-time default, live connectivity test button, optional developer Preview Mode toggle (off by default), and link to About.
15. **About (`AboutView`):** Project overview, academic DIP context, model (`YOLO11n` COCO class `56`) & known limitations (not a chair-material/subtype classifier; confidence ≠ accuracy; stateless/no DB).

---

## 3. Accessibility & UX Honesty

- Safe areas respected across iPhone notches and home indicators.
- Scrollable layouts prevent vertical overflow on compact displays and larger accessibility text scales.
- No fabricated metrics, no hidden sample data on network failures, and clear preview badges (`PREVIEW SAMPLE`) whenever bundled sample fixtures are explicitly opened.
