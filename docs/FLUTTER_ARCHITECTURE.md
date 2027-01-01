# ChairVision — Flutter Mobile Architecture (Phase 6)

This document describes the architecture, GetX state-management lifecycle, folder structure, and routing of the ChairVision Flutter mobile application (`mobile/`).

---

## 1. Design Principles

- **Modular GetX Architecture:** Named routes (`AppRoutes` / `AppPages`), permanent app-wide services registered in `InitialBinding`, and route-local state cleanly disposed when views pop.
- **Stateless Backend Integration (No Database / No Auth):** Only lightweight preferences (backend URL, theme mode, default profile/DIP mode/thresholds, preview toggle) are persisted via `SharedPreferences`. No SQLite, Hive, Firebase, user login, or scan history storage is included.
- **Contract-Driven Models:** All Dart models mirror the exact Phase 5 FastAPI Pydantic schemas documented in [`FLUTTER_API_CONTRACT.md`](FLUTTER_API_CONTRACT.md).
- **Safe Session State:** `ScanSessionService` holds the current in-memory photograph, prepared upload metadata, detection configuration overrides, and active API results across the capture → preview → config → processing → results → comparison/DIP flow.
- **Honest Offline & Preview Separation:** Preview Mode (`ENABLE_PREVIEW_MODE`, disabled by default) is strictly opt-in, visibly labeled as sample data, and never triggered automatically when a real backend request fails.

---

## 2. Directory Structure (`mobile/lib/`)

```text
mobile/lib/
├── main.dart                                 # Initializes Flutter bindings, SettingsService, ChairVisionApp
└── app/
    ├── app.dart                              # GetMaterialApp, themes, initialBinding, routes
    ├── bindings/
    │   └── initial_binding.dart              # Permanent services (Settings, Session, API, Prep, Export, Preview)
    ├── routes/
    │   ├── app_routes.dart                   # Named route constants
    │   └── app_pages.dart                    # GetPage definitions
    ├── core/
    │   ├── config/
    │   │   ├── app_config.dart               # App metadata & --dart-define compile-time flags
    │   │   └── api_config.dart               # Endpoint paths, timeouts, limits, defaults
    │   ├── network/
    │   │   ├── api_client.dart               # Dio client, timeouts, safe logging, CancelToken support
    │   │   ├── api_exception.dart            # Typed API exception model
    │   │   └── api_error_mapper.dart         # Maps Dio & FastAPI error envelopes to user messages
    │   ├── theme/
    │   │   ├── app_colors.dart               # Emerald-green Light/Dark palette & semantic colors
    │   │   ├── app_spacing.dart              # Consistent spacing/radius tokens
    │   │   └── app_theme.dart                # Material 3 Light & Dark ThemeData
    │   └── utils/
    │       ├── formatters.dart               # Label, percentage, byte size, duration formatters
    │       ├── image_utils.dart              # CoordinateMapper (BoxFit.contain letterbox math)
    │       ├── safe_base64_decoder.dart      # Validated Base64 image decoder
    │       └── validators.dart               # Backend URL & range validators
    ├── data/
    │   ├── models/
    │   │   ├── health_capabilities_models.dart
    │   │   ├── detection_models.dart         # DetectResponseModel (enforces total_chairs == detections.length)
    │   │   └── analysis_models.dart          # CompareResponseModel, PreprocessResponseModel, HistogramModel
    │   └── services/
    │       ├── chairvision_api_service.dart  # HTTP API wrapper for all Phase 5 endpoints
    │       ├── image_preparation_service.dart# Magic-byte detection & native HEIC/MPO -> JPEG conversion
    │       ├── preview_data_service.dart     # Loads bundled assets/preview/* fixture (opt-in only)
    │       ├── result_export_service.dart    # Gallery save (gal), share sheet (share_plus), summary text
    │       ├── scan_session_service.dart     # Shared in-memory scan session state
    │       └── settings_service.dart         # SharedPreferences lightweight preferences
    ├── shared/
    │   └── widgets/
    │       ├── chairvision_logo.dart         # Original vector ChairVision emblem
    │       ├── common_widgets.dart           # MetricCard, BackendStatusBadge, SectionHeader, Empty/Error views
    │       └── interactive_bbox_viewer.dart  # Pinch-zoom, pan, reset & interactive bbox CustomPainter
    └── modules/
        ├── splash/splash_view.dart
        ├── main_shell/main_shell_view.dart   # 4-tab shell (Home, Scan, Analysis, Settings)
        ├── home/home_view.dart
        ├── home/scan_actions.dart            # Reusable camera/gallery/health/preview actions
        ├── camera/camera_view.dart           # Live preview, capture, flash, tap-to-focus, switch camera
        ├── image_preview/image_preview_view.dart
        ├── detection_config/detection_config_view.dart
        ├── processing/processing_view.dart   # Upload %, cancel token, duplicate-submit guard
        ├── results/results_view.dart
        ├── detection_details/detection_details_view.dart
        ├── image_viewer/image_viewer_view.dart
        ├── comparison/comparison_view.dart
        ├── dip_analysis/dip_analysis_view.dart
        ├── settings/settings_view.dart
        └── about/about_view.dart
```

---

## 3. Navigation & Scan Flow

```mermaid
flowchart LR
    Splash["SplashView"] --> Shell["MainShellView<br/>(Home | Scan | Analysis | Settings)"]
    Shell --> Camera["CameraView"]
    Shell --> Gallery["Native Gallery Picker"]
    Camera --> Preview["ImagePreviewView"]
    Gallery --> Preview
    Preview --> Config["DetectionConfigView"]
    Config --> Preview
    Preview --> Processing["ProcessingView<br/>(Cancelable Upload)"]
    Processing --> Results["ResultsView"]
    Results --> Details["DetectionDetailsView"]
    Results --> Viewer["ImageViewerView"]
    Results --> Compare["ComparisonView<br/>(/api/v1/compare)"]
    Results --> DIP["DipAnalysisView<br/>(/api/v1/preprocess)"]
    Shell --> Settings["SettingsView"]
    Settings --> About["AboutView"]
```

---

## 4. State Management & Lifecycle Safeguards

- **Permanent Services (`InitialBinding`):** `SettingsService`, `ScanSessionService`, `ChairVisionApiService`, `ImagePreparationService`, `ResultExportService`, `PreviewDataService`. Every registration checks `Get.isRegistered<T>()` to stay idempotent across widget tests.
- **No Unrelated-Route Controller Lookups:** Scan parameters and images live in permanent `ScanSessionService`, eliminating `"DetectionConfigController not found"` errors when navigating back and forth between preview, settings, processing, and results.
- **Safe Disposal:** `CameraController`, `TextEditingController`, `AnimationController`, `TransformationController`, and Dio `CancelToken` instances are disposed in their widget `dispose()` methods or canceled when navigating away.
- **Flutter 3.50.2 & GetX Note:** Flutter 3.50.2 marks `package:flutter/material.dart` deprecated in favor of `package:material_ui/material_ui.dart`. However, `get: 4.7.3` (`GetMaterialApp`, `Get.changeThemeMode`) still requires `ThemeData` and `ThemeMode` from `package:flutter/material.dart`, and `material_ui: 1.14.0` defines distinct incompatible classes with the same names. All ChairVision files therefore intentionally import `package:flutter/material.dart` until GetX supports `package:material_ui/material_ui.dart`.

---

## 5. Key Dependencies (`mobile/pubspec.yaml`)

| Package | Constraint | Purpose |
| --- | --- | --- |
| `get` | `^4.7.2` | State management, dependency injection, named routing |
| `dio` | `^5.8.0+1` | HTTP networking, multipart uploads, progress callbacks, cancellation |
| `camera` | `^0.11.1` | Live rear-camera preview, still capture, flash, tap-to-focus |
| `image_picker` | `^1.1.2` | Native iOS/Android gallery selection (limited picker friendly) |
| `flutter_image_compress` | `^2.4.0` | Native HEIC/HEIF/MPO → JPEG conversion, EXIF normalization, metadata stripping |
| `path_provider` / `path` | `^2.1.5` / `^1.9.1` | Temporary file paths & safe cleanup |
| `share_plus` | `^10.1.4` | Native OS share sheet for annotated images & summaries |
| `gal` | `^2.3.1` | Save annotated images to photo gallery |
| `shared_preferences` | `^2.5.3` | Lightweight preference storage (no DB) |
| `fl_chart` | `^0.71.0` | Grayscale histogram visualization in DIP Analysis Lab |
