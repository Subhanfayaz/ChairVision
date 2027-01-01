# ChairVision — Local Backend Setup & Commands

## Start Locally
```bash
cd /Users/subhanfayaz/Development/ChairVision/backend
source .venv/bin/activate
TRUSTED_HOSTS=localhost,127.0.0.1,192.168.100.224 python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
- `TRUSTED_HOSTS` must include the MacBook's LAN IP when accessed from a physical iPhone (default is `localhost,127.0.0.1,testserver`).
- Use a single worker (no `--reload` during benchmarks).
- Do **not** expose this dev server publicly.

## Local URLs & LAN Address
- Root: `http://127.0.0.1:8000/`
- Health: `http://127.0.0.1:8000/health`
- Swagger UI: `http://127.0.0.1:8000/docs`
- Capabilities: `http://127.0.0.1:8000/api/v1/capabilities`
- Current detected MacBook Wi-Fi (`en0`) LAN IP: **`192.168.100.224`** (`http://192.168.100.224:8000`). Refresh anytime with:
  ```bash
  ipconfig getifaddr en0
  ```

## Quick `curl` Test
```bash
curl -X POST http://127.0.0.1:8000/api/v1/detect \
  -F "image=@test_images/classrooms/classroom_01.jpg" \
  -F "profile=auto" \
  -F "mode=adaptive" \
  -F "include_annotated_image=false"
```

## Future Railway Deployment Notes (Phase 8)
- Install CPU-only PyTorch wheels in Dockerfile to keep image small and avoid CUDA downloads.
- Supply `backend/weights/yolo11n.pt` during Docker build or mounted volume (since `*.pt` is gitignored).
- Bind Uvicorn to `--host 0.0.0.0 --port $PORT` with a single worker (`--workers 1`) and point Railway health check to `/health/ready`.
- Review Ultralytics AGPL-3.0 license obligations before public deployment.
