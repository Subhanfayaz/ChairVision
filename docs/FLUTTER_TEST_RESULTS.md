# ChairVision — Flutter Test & Build Results (Phase 6)

All results below reflect actual commands executed on the host macOS Apple Silicon M5 environment during Phase 6.

---

## 1. Environment Versions

| Component | Verified Value |
| --- | --- |
| OS | macOS 27.3 (`arm64`, Apple M5, 16 GB RAM) |
| Flutter | 3.50.2 (stable) |
| Dart | 3.14.2 |
| Xcode | 27.2 (`27B52`) |
| CocoaPods | 1.17.0 |
| Java (Temurin) | OpenJDK 21.0.13.1 |
| Android SDK | Present at `~/Library/Android/sdk` (`adb` not on `PATH`; APK build not executed in Phase 6) |
| Connected iPhone | `Rexx` (`00008110-001640EA34EA801E`, iOS 27.2.1 `24B156`) |
| Active MacBook LAN IP (`en0`) | `192.168.100.224` |
| iOS Deployment Target / Bundle ID | `15.0` / `com.chairvision.chairvision` |
| Existing Signing Team (preserved) | `74D5J6YRAT` |

---

## 2. Formatting (`dart format lib test`)

- **Result:** Passed — `Formatted 46 files (0 changed)` after final cleanup.

---

## 3. Static Analysis (`flutter analyze --no-fatal-infos`)

- **Command:** `cd mobile && flutter analyze --no-fatal-infos`
- **Exit Code:** `0`
- **Errors:** `0`
- **Warnings:** `0`
- **Infos:** `24` — all are Flutter 3.50.2's deprecation notice on `package:flutter/material.dart` recommending `package:material_ui/material_ui.dart`.
- **Why not migrated to `package:material_ui/material_ui.dart`:** We tested switching imports to `package:material_ui/material_ui.dart` (`material_ui 1.14.0`). It failed type-checking with `get: 4.7.3` (`GetMaterialApp`, `Get.changeThemeMode`) because `material_ui 1.14.0` defines separate `ThemeData` and `ThemeMode` classes incompatible with `package:flutter/material.dart`. All 24 imports were intentionally reverted to `package:flutter/material.dart` for runtime theme consistency with GetX.

---

## 4. Automated Flutter Tests (`flutter test`)

- **Command:** `cd mobile && flutter test`
- **Result:** **14 passed, 0 failed, 0 skipped**

### Unit Tests (`mobile/test/models_and_utils_test.dart`) — 10 passed
1. Parses `HealthModel` and `CapabilitiesModel`
2. Parses zero-chair `DetectResponseModel` with `null` confidence stats
3. Rejects mismatched `total_chairs` vs `detections.length`
4. Parses `CompareResponseModel` and `PreprocessResponseModel`
5. Validates backend URLs safely
6. Decodes Base64 safely
7. Detects image magic bytes accurately (`JPEG`, `PNG`, `WEBP`, `HEIC`, `MPO`)
8. Maps bounding boxes accounting for `BoxFit.contain` letterboxing
9. Formatters handle `null` cleanly
10. `SettingsService` persists lightweight preferences

### Widget Tests (`mobile/test/widget_test.dart`) — 4 passed
11. Home screen renders hero and actions in light theme
12. Detection config screen shows all four profiles (`Auto`, `Fast`, `Balanced`, `High Accuracy`) and DIP mode chips
13. Results screen handles zero-chair and dark theme cleanly
14. Results screen displays chair count (`3`) and mean confidence (`85.0%`)

---

## 5. Issues Found & Fixed During Verification

1. **Nested dynamic map casts in API models:** `DetectResponseModel.fromJson`, `CompareResponseModel.fromJson`, and `PreprocessResponseModel.fromJson` threw `_TypeError` when nested `images`, `timings_ms`, or `histograms` maps were inferred as `_Map<dynamic, dynamic>`. Fixed by normalizing via `Map<String, dynamic>.from(...)` after `is Map` checks.
2. **Widget test expectation:** `Detection config screen shows all four profiles` found `2` widgets with text `"Balanced"` because both the **Balanced** detection profile card and **Balanced** DIP mode chip are visible. Updated expectation to `findsNWidgets(2)`.
3. **Minor analyzer infos:** Cleaned `prefer_initializing_formals` (`initial_binding.dart`), `unintended_html_in_doc_comment` (`app_config.dart`), `unnecessary_import` (`preview_data_service.dart`), and `use_null_aware_elements` (`common_widgets.dart`).
4. **LAN `TRUSTED_HOSTS` backend finding:** Smoke-testing `http://192.168.100.224:8000` initially returned `Invalid host header` because `APISettings.trusted_hosts` defaults to `("localhost", "127.0.0.1", "testserver")`. Passing `TRUSTED_HOSTS=localhost,127.0.0.1,192.168.100.224` resolved all endpoints to `HTTP 200` without modifying backend code.

---

## 6. iOS Build & Physical Device Status

- **Unsigned Device Build:** `flutter build ios --debug --no-codesign`
  - **Exit Code:** `0`
  - **SPM Dependencies Resolved:** `SDWebImage`, `SDWebImageWebPCoder`, `libwebp-Xcode`
  - **Xcode Build Time:** `28.4s`
  - **Output:** `mobile/build/ios/iphoneos/Runner.app`
- **Signing Configuration Check:** `flutter build ios --debug --config-only` succeeded and detected automatic signing team `74D5J6YRAT`.
- **Android Debug APK:** Not executed in Phase 6 (`adb` not on `PATH`; `~/Library/Android/sdk` and OpenJDK 21 are present).
- **Physical iPhone Install & E2E Camera/HEIC Testing:** Not executed yet — deferred to **Phase 7**.

---

## 7. Live Backend LAN Smoke Test

Command run with `TRUSTED_HOSTS=localhost,127.0.0.1,192.168.100.224` (server stopped cleanly after checks):

| Endpoint | HTTP Status | Key Verified Fields |
| --- | --- | --- |
| `GET http://192.168.100.224:8000/health` | `200` | `status: "healthy"`, `ready: true`, `model.name: "YOLO11n"`, `chair_class_id: 56`, `device: "mps"` |
| `GET http://192.168.100.224:8000/health/ready` | `200` | `status: "ready"`, `ready: true`, `model_loaded: true` |
| `GET http://192.168.100.224:8000/api/v1/capabilities` | `200` | `supported_profiles`, `supported_dip_modes`, `15.0 MB` / `25,000,000` px limits, `actual_device: "mps"` |

Backend source code was **not** modified during Phase 6; Phase 5's `97/97` backend pytest suite remains unchanged.

---

## 8. Known Limitations / Phase 8 Notes

- **Phase 5 backend optimization note:** `POST /api/v1/detect` computes unused Canny/histogram/morphological edge maps (~1.3s overhead on 12 MP `classroom_01.jpg`). Deferred to Phase 8 optimization (backend untouched in Phase 6).
- **Model limitation:** Pretrained `YOLO11n` detects COCO class `56` (`chair`) only and does not classify chair materials or subtypes.
- **No ground-truth accuracy guarantee:** Higher detection count or confidence score does not guarantee improved accuracy.
