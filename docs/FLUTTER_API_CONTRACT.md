# ChairVision — Flutter API Contract (Phase 6 Handoff)

This document defines the exact backend contract for Phase 6 Flutter (`GetX`) integration.

## 1. Base URL Configuration
- **Local macOS dev (detected LAN IP):** `http://192.168.100.224:8000` (run `ipconfig getifaddr en0` if DHCP IP changes).
- **Local simulator / desktop:** `http://127.0.0.1:8000`.
- **Production (Phase 8 Railway):** Inject via `--dart-define=API_BASE_URL=https://<your-railway-domain>`.

## 2. Core Endpoints
- Discovery on app launch: `GET /api/v1/capabilities`
- Health check: `GET /health/ready`
- Detect: `POST /api/v1/detect` (`multipart/form-data`, file field name: **`image`**)
- Compare: `POST /api/v1/compare` (`multipart/form-data`, file field name: **`image`**)
- DIP demo: `POST /api/v1/preprocess` (`multipart/form-data`, file field name: **`image`**)

## 3. Supported Form Values
- **`profile`:** `fast` | `balanced` | `high_accuracy` | `auto` (default `auto`)
- **`mode`:** `original` | `balanced` | `low_light` | `adaptive` (default `adaptive`)
- **`confidence` / `iou`:** `0.10`–`0.90` (defaults `0.25` / `0.45`)
- **`output_format`:** `jpeg` (default, quality `85`) | `png`

## 4. Coordinate & Image Decoding Contract
- Every `bbox` (`x1, y1, x2, y2, width, height, center_x, center_y`) and `normalized_bbox` (`[0, 1]`) refers to the **EXIF-normalized original photograph** — **not** the appended top header banner on `images.annotated`.
- Base64 images in `images.*`: `{ mime_type, encoding: "base64", width, height, byte_size, data }`. Decode with `base64Decode(data)` and display via `Image.memory(bytes)`.
- When displaying `images.annotated` with a custom overlay, account for the top header banner (`image_information.annotated_includes_banner == true`).

## 5. iPhone Image Format Requirement
- Convert iPhone **HEIC/HEIF** and **MPO** captures to standard single-frame **JPEG** on-device before upload (e.g., via `image_picker` / native converter).
- Backend validates magic bytes and strictly accepts `JPEG`, `PNG`, and `WEBP` (max `15 MB`, `25 MP`).

## 6. Recommended Flutter Timeouts, Retries & Error Mapping
- Connect timeout: `10s`; Send/Receive timeout: `60s` (`HIGH_ACCURACY` / Railway CPU cold start).
- Show explicit loading states and allow retry on `429` (`RATE_LIMIT_EXCEEDED`), `503` (`SERVER_BUSY` / `MODEL_NOT_READY`), and network timeouts (respect `Retry-After` header).
- Suggested GetX layout: `lib/app/{bindings,controllers,models,services,views}/` with a reusable `ChairVisionApiService` (Dio or `http`).
