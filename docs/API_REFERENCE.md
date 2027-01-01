# ChairVision — API Reference (`v1`)

Interactive docs available when running locally at `/docs` (Swagger UI), `/redoc`, and `/openapi.json`.

## Endpoints
| Method | Path | Rate-Limited? | Purpose |
| --- | --- | --- | --- |
| `GET` | `/` | No | Service name, version, links |
| `GET` | `/health` | No | Service health + loaded model + actual device |
| `GET` | `/health/live` | No | Liveness probe (`200`) |
| `GET` | `/health/ready` | No | Readiness probe (`200` if model loaded, else `503`) |
| `GET` | `/api/v1/capabilities` | No | Supported profiles, modes, formats, limits, device |
| `POST` | `/api/v1/detect` | Yes | Chair detection, counting, optional annotated/diagnostic images |
| `POST` | `/api/v1/compare` | Yes | Original vs. DIP-enhanced detection with **locked strategy** |
| `POST` | `/api/v1/preprocess` | Yes | Phase 2 DIP preprocessing only (no YOLO inference) |

## `POST /api/v1/detect` (`multipart/form-data`)
- Required: `image` (`JPEG`, `PNG`, `WEBP`; max `15 MB`, `25 MP`)
- Optional form fields: `profile` (`fast`|`balanced`|`high_accuracy`|`auto`, default `auto`), `mode` (`original`|`balanced`|`low_light`|`adaptive`, default `adaptive`), `confidence` (`0.10–0.90`, default `0.25`), `iou` (`0.10–0.90`, default `0.45`), `imgsz` (optional override `640|960|1280` for `fast`/`balanced`), `include_annotated_image` (`true`), `include_enhanced_image` (`false`), `include_original_image` (`false`), `include_diagnostics` (`false`), `output_format` (`jpeg`|`png`, default `jpeg`), `output_quality` (`1–100`, default `85`).

## `POST /api/v1/compare` (`multipart/form-data`)
- Required: `image`
- Optional: `profile`, `mode`, `confidence`, `iou`, `same_size` (`true` isolates enhancement from resizing), `include_images` (`true`), `output_format`, `output_quality`.
- Resolves strategy once on the original image and **locks** it for both runs.

## `POST /api/v1/preprocess` (`multipart/form-data`)
- Required: `image`
- Optional: `mode`, `include_enhanced_image` (`true`), `include_edge_images` (`false`), `include_histograms` (`true`), `output_format`, `output_quality`.
- Never invokes YOLO11n.

## Error Envelope (All Non-2xx)
```json
{
  "success": false,
  "request_id": "hex-id",
  "error": {
    "code": "INVALID_IMAGE",
    "message": "The uploaded file is not a valid or readable image.",
    "details": null
  }
}
```
Codes: `EMPTY_FILE` (400), `INVALID_IMAGE` (400), `IMAGE_TOO_LARGE` (400), `FILE_TOO_LARGE` (413), `RESPONSE_TOO_LARGE` (413), `UNSUPPORTED_IMAGE_FORMAT` (415), `INVALID_CONFIGURATION` (422), `RATE_LIMIT_EXCEEDED` (429), `MODEL_NOT_READY` (503), `SERVER_BUSY` (503), `DETECTION_FAILED` (500), `PROCESSING_FAILED` (400/500), `INTERNAL_SERVER_ERROR` (500).
