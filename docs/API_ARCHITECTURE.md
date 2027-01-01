# ChairVision — FastAPI Backend Architecture

Implemented in Phase 5 under [backend/app](file:///Users/subhanfayaz/Development/ChairVision/backend/app).

## Layer Separation
1. **HTTP Transport (`app/api/routes/`):** Thin async endpoints handling multipart reads, rate limiting, readiness checks, and structured logging.
2. **Core Infrastructure (`app/core/`):** Environment-backed `APISettings`, FastAPI `lifespan` (single shared `ModelService` loaded + warmed once), `InferenceConcurrencyManager` (bounded single-worker thread pool with waiting queue and cancellation-safe slot retention), `InMemoryRateLimiter`, uniform JSON `error_handlers`, `RequestContextMiddleware` (`X-Request-ID`, security headers), and JSON logging.
3. **Schemas (`app/schemas/`):** Strongly typed Pydantic request/response contracts (`api_responses.py`, `health.py`, `capabilities.py`, `errors.py`) reusing Phase 2–4 models.
4. **Orchestration (`app/services/api_detection_service.py`):** Coordinates Phase 2 DIP, Phase 3 detection, Phase 4 tiling/fusion/profiles, and clean metadata-stripping Base64 encoding (`image_encoding.py`).
5. **Utilities (`app/utils/`):** Streaming `read_upload_bytes_safely()` (64 KB chunk guard, ignores filenames/MIME), `encode_image_to_base64()`.

## Key Operational Invariants
- **Single model instance per process:** Loaded once during FastAPI `lifespan` startup; never reloaded per request.
- **Non-blocking event loop:** All OpenCV/PyTorch work executes inside `InferenceConcurrencyManager`'s bounded executor.
- **Stateless (no database):** Zero permanent storage of uploaded photographs.
- **Cancellation safety:** If an HTTP client disconnects during native inference, the worker slot stays occupied until the thread actually exits.
