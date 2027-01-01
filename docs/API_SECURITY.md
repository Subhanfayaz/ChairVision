# ChairVision — API Security & Operational Controls

- **CORS:** Explicit allowlist (`CORS_ALLOWED_ORIGINS`); `allow_credentials=False` (never `*` with credentials).
- **Trusted Hosts:** Enabled via `TrustedHostMiddleware` (`TRUSTED_HOSTS`).
- **Security Headers:** `X-Request-ID`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`.
- **Upload Safety:** Streams in 64 KB chunks with strict 15 MB byte limit and `Content-Length` pre-check; ignores client filename/extension/MIME; validates actual image container bytes; never writes uploaded files to disk; bypasses Ultralytics' `PIL.Image.open` auto-install monkey-patch.
- **Metadata Stripping:** All returned JPEG/PNG images are re-encoded from NumPy arrays with OpenCV (zero EXIF/GPS leaked back).
- **Rate Limiting:** Bounded in-memory sliding window (`30 req/min` default, `10,000` max tracked clients). Exempts `/`, `/health*`, and `/api/v1/capabilities`. Limitations: resets on restart, per-process only, and shared campus Wi-Fi NAT groups clients by IP. `X-Forwarded-For` is ignored unless `TRUST_PROXY_HEADERS=true` and peer IP is in `TRUSTED_PROXIES`.
- **Safe Errors & Logs:** Zero stack traces, internal filesystem paths, secrets, or Base64/raw image bytes in responses or JSON logs.
- **Public Deployment Note:** Before exposing an unauthenticated Railway endpoint publicly, tighten rate limits, verify CORS/trusted hosts, consider Railway proxy header config, and review Ultralytics AGPL-3.0 / commercial licensing requirements.
