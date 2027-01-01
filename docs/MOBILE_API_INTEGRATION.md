# ChairVision — Mobile API Integration Guide (Phase 6)

This guide maps the ChairVision Flutter networking layer (`mobile/lib/app/core/network/` and `mobile/lib/app/data/`) directly to the Phase 5 FastAPI backend contract ([`FLUTTER_API_CONTRACT.md`](FLUTTER_API_CONTRACT.md)).

---

## 1. Base URL Configuration

- **Compile-time flag:** `--dart-define=API_BASE_URL=<url>` (read in `AppConfig.buildTimeApiBaseUrl`).
- **Default value:** `http://192.168.100.224:8000` (never `localhost`, which points to the iPhone itself on physical devices).
- **Runtime override:** Editable in **Settings → Backend Server → API Base URL**, validated by `AppValidators.validateBackendUrl` (requires `http://` or `https://` scheme and valid host, strips trailing slash), persisted in `SharedPreferences`, and resettable to the build-time value.
- **Railway readiness:** Switching to an HTTPS Railway URL requires only passing `--dart-define=API_BASE_URL=https://<service>.up.railway.app` or updating the Settings field — no code changes.

---

## 2. Dio Client & Timeouts (`ApiClient`)

| Setting | Value | Rationale |
| --- | --- | --- |
| Connect timeout | `15 s` | Fast detection of unreachable LAN hosts / offline state |
| Send timeout | `90 s` | Supports up to ~15 MB native-resolution uploads on slower Wi-Fi |
| Receive timeout | `120 s` | Covers dense classroom tiled CPU/MPS inference |
| Health-check timeout | `6 s` | Prevents blocking splash/UI startup when backend is offline |

### Safety Guarantees
- **No Base64 / binary payload logging:** Interceptors log only method, path, status code, and short metadata — never multipart image bytes or Base64 strings.
- **No blind POST retries:** Expensive detection/compare/preprocess `POST` requests are never automatically retried. Only user-triggered actions re-submit.
- **Cancellation:** `ProcessingView` passes a Dio `CancelToken` so users can abort uploads/requests cleanly.

---

## 3. Endpoint Mapping (`ChairVisionApiService`)

| Method | Backend Route | Flutter Service Method | Response Model |
| --- | --- | --- | --- |
| `GET` | `/health` | `checkHealth()` | `HealthModel` |
| `GET` | `/health/ready` | `checkReady()` | `HealthModel` |
| `GET` | `/api/v1/capabilities` | `fetchCapabilities()` | `CapabilitiesModel` |
| `POST` | `/api/v1/detect` | `detectChairs(...)` | `DetectResponseModel` |
| `POST` | `/api/v1/compare` | `compareOriginalVsEnhanced(...)` | `CompareResponseModel` |
| `POST` | `/api/v1/preprocess` | `preprocessImage(...)` | `PreprocessResponseModel` |

All three `POST` endpoints send `multipart/form-data` with the file under field name `image`.

### Form Fields Sent to `/api/v1/detect`
- `image` (required file: JPEG, PNG, or WEBP)
- `profile` (`auto`, `fast`, `balanced`, `high_accuracy`)
- `mode` (`original`, `balanced`, `low_light`, `adaptive`)
- `confidence` (`0.10`–`0.90`, default `0.25`)
- `iou` (`0.10`–`0.90`, default `0.45`)
- `include_annotated_image` (default `true`)
- `include_enhanced_image` (default `false`)
- `include_original_image` (default `false`)
- `include_diagnostics` (default `false`)
- `output_format` (`jpeg` or `png`, default `jpeg`)
- `output_quality` (default `85`)

---

## 4. Coordinate & Base64 Contracts

- **Bounding Boxes:** Every `bbox` (`x1, y1, x2, y2`) and `normalized_bbox` refers to the **EXIF-normalized original photograph**, NOT the backend-appended header banner on `images.annotated`. The interactive overlay (`InteractiveBboxViewer`) therefore renders boxes over the normalized original image only.
- **Invariant Check:** `DetectionResultBlockModel.fromJson` asserts `total_chairs == detections.length` and throws a clear `FormatException` on inconsistent payloads.
- **Null-Safe Stats:** Zero-chair responses return `confidence_statistics` with `minimum`, `maximum`, and `mean` as `null` — handled safely by models and formatters without displaying fake `0%` confidence.
- **Map Normalization:** Nested JSON objects (`images`, `timings_ms`, `histograms`) are normalized via `Map<String, dynamic>.from(...)` so dynamic maps never raise cast errors.
- **Error Mapping (`ApiErrorMapper`):** Translates FastAPI structured error envelopes (`error.code`, `error.message`), HTTP status codes (`400`, `413`, `415`, `422`, `429`, `500`, `503`), timeouts, DNS failures, and connection refusals into concise, actionable user messages.

---

## 5. Development Preview Mode

- Bundled fixture: `mobile/assets/preview/sample_classroom.jpg` (800 px wide) + `sample_detect_response.json` (Base64 stripped).
- Disabled by default (`ENABLE_PREVIEW_MODE=false`).
- Enabled only via `--dart-define=ENABLE_PREVIEW_MODE=true` or the Settings developer switch.
- Always displays a prominent `PREVIEW SAMPLE` indicator and is **never** shown as a fallback when a live API request fails.
