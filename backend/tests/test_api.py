"""Comprehensive FastAPI automated tests using deterministic mocked inference."""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.concurrency import InferenceConcurrencyManager, ServerBusyError
from app.core.lifespan import build_runtime_state
from app.core.settings import APISettings
from app.main import create_app
from app.services.model_service import ModelService


class _DeterministicModel:
    names = {0: "person", 56: "chair"}

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.calls = 0

    def predict(self, source, **_kwargs):
        self.calls += 1
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        h, w = source.shape[:2]
        # Return 0 chairs for very dark/uniform black images, 2 chairs otherwise
        if float(source.mean()) < 10.0:
            xyxy = np.zeros((0, 4), dtype=np.float32)
            conf = np.zeros((0,), dtype=np.float32)
            cls = np.zeros((0,), dtype=np.float32)
        else:
            xyxy = np.array(
                [
                    [w * 0.10, h * 0.20, w * 0.35, h * 0.70],
                    [w * 0.55, h * 0.22, w * 0.80, h * 0.72],
                    [w * 0.20, h * 0.10, w * 0.40, h * 0.60],  # person -> filtered out
                ],
                dtype=np.float32,
            )
            conf = np.array([0.94, 0.87, 0.99], dtype=np.float32)
            cls = np.array([56, 56, 0], dtype=np.float32)
        return [SimpleNamespace(boxes=SimpleNamespace(xyxy=xyxy, conf=conf, cls=cls))]


def _make_jpeg_bytes(w: int = 320, h: int = 240, fill: int = 128) -> bytes:
    arr = np.full((h, w, 3), fill, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_test_client(
    tmp_path: Path,
    *,
    ready: bool = True,
    rate_limit: int = 30,
    max_upload_mb: float = 15.0,
    max_image_pixels: int = 25_000_000,
    delay_s: float = 0.0,
) -> tuple[TestClient, _DeterministicModel]:
    weights = tmp_path / "yolo11n.pt"
    weights.write_bytes(b"stub")
    fake = _DeterministicModel(delay_s=delay_s)
    ms = ModelService(weights_path=weights, model_factory=lambda _p: fake)
    settings = APISettings(
        model_path=weights,
        enable_startup_warmup=False,
        rate_limit_per_minute=rate_limit,
        max_upload_mb=max_upload_mb,
        max_image_pixels=max_image_pixels,
        trusted_hosts=("testserver", "localhost", "127.0.0.1"),
    )
    state = build_runtime_state(settings, model_service=ms, auto_load_model=ready)
    app = create_app(settings=settings, runtime_state=state)
    return TestClient(app), fake


def test_root_health_live_ready_and_not_ready(tmp_path: Path) -> None:
    client, _ = _make_test_client(tmp_path, ready=True)
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["name"] == "ChairVision API"
    assert "X-Request-ID" in r_root.headers
    assert r_root.headers["X-Content-Type-Options"] == "nosniff"

    assert client.get("/health/live").status_code == 200
    r_ready = client.get("/health/ready")
    assert r_ready.status_code == 200 and r_ready.json()["ready"] is True

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["model"]["loaded"] is True
    assert r_health.json()["model"]["chair_class_id"] == 56

    # Not-ready app returns HTTP 503
    client_nr, _ = _make_test_client(tmp_path, ready=False)
    assert client_nr.get("/health/ready").status_code == 503
    r_det = client_nr.post(
        "/api/v1/detect",
        files={"image": ("test.jpg", _make_jpeg_bytes(), "image/jpeg")},
    )
    assert r_det.status_code == 503
    assert r_det.json()["error"]["code"] == "MODEL_NOT_READY"


def test_capabilities_endpoint(tmp_path: Path) -> None:
    client, _ = _make_test_client(tmp_path)
    r = client.get("/api/v1/capabilities")
    assert r.status_code == 200
    body = r.json()
    assert body["supported_profiles"] == ["fast", "balanced", "high_accuracy", "auto"]
    assert body["supported_dip_modes"] == ["original", "balanced", "low_light", "adaptive"]
    assert body["chair_class_id"] == 56
    assert body["max_upload_mb"] == 15.0
    assert body["comparison_available"] is True
    assert body["tiled_inference_available"] is True


@pytest.mark.parametrize("profile", ["fast", "balanced", "high_accuracy", "auto"])
def test_detect_endpoint_all_profiles_and_base64(tmp_path: Path, profile: str) -> None:
    client, fake = _make_test_client(tmp_path)
    r = client.post(
        "/api/v1/detect",
        files={"image": ("../../etc/passwd.jpg", _make_jpeg_bytes(), "image/jpeg")},
        data={
            "profile": profile,
            "mode": "adaptive",
            "confidence": "0.25",
            "iou": "0.45",
            "include_annotated_image": "true",
            "output_format": "jpeg",
            "output_quality": "80",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["success"] is True
    assert body["result"]["total_chairs"] == len(body["result"]["detections"]) == 2
    assert body["result"]["confidence_statistics"]["minimum"] == 0.87
    assert body["result"]["confidence_statistics"]["maximum"] == 0.94
    assert body["processing"]["requested_profile"] == profile
    assert body["image_information"]["annotated_includes_banner"] is True
    assert body["images"]["annotated"] is not None
    # Verify valid Base64 image decoding
    raw_img = base64.b64decode(body["images"]["annotated"]["data"])
    assert len(raw_img) == body["images"]["annotated"]["byte_size"]
    with Image.open(io.BytesIO(raw_img)) as decoded:
        assert decoded.format == "JPEG"
    assert fake.calls >= 1


def test_detect_zero_chairs_and_no_image_outputs(tmp_path: Path) -> None:
    client, _ = _make_test_client(tmp_path)
    r = client.post(
        "/api/v1/detect",
        files={"image": ("dark.jpg", _make_jpeg_bytes(fill=0), "image/jpeg")},
        data={"include_annotated_image": "false"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["result"]["total_chairs"] == 0
    assert body["result"]["detections"] == []
    assert body["result"]["confidence_statistics"]["mean"] is None
    assert body["images"]["annotated"] is None


def test_compare_endpoint_locked_strategy_and_images(tmp_path: Path) -> None:
    client, _ = _make_test_client(tmp_path)
    r = client.post(
        "/api/v1/compare",
        files={"image": ("room.jpg", _make_jpeg_bytes(), "image/jpeg")},
        data={"profile": "auto", "mode": "balanced", "same_size": "true", "include_images": "true"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["original_count"] == 2
    assert body["enhanced_count"] == 2
    assert body["count_difference"] == 0
    assert body["locked_strategy"] in ("global", "tiled", "fused")
    assert body["images"]["side_by_side"] is not None


def test_preprocess_endpoint_runs_without_yolo(tmp_path: Path) -> None:
    client, fake = _make_test_client(tmp_path, ready=False)  # model NOT loaded!
    r = client.post(
        "/api/v1/preprocess",
        files={"image": ("room.jpg", _make_jpeg_bytes(), "image/jpeg")},
        data={"mode": "low_light", "include_enhanced_image": "true", "include_edge_images": "true"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["dip_mode"] == "low_light"
    assert body["images"]["enhanced"] is not None
    assert body["images"]["canny_edges"] is not None
    assert fake.calls == 0  # ZERO YOLO calls!


def test_validation_and_error_responses(tmp_path: Path) -> None:
    client, _ = _make_test_client(tmp_path, max_upload_mb=0.05, max_image_pixels=500_000)

    # Empty file -> 400 EMPTY_FILE
    r_empty = client.post("/api/v1/detect", files={"image": ("e.jpg", b"", "image/jpeg")})
    assert r_empty.status_code == 400 and r_empty.json()["error"]["code"] == "EMPTY_FILE"

    # Corrupted bytes -> 400 INVALID_IMAGE
    r_bad = client.post("/api/v1/detect", files={"image": ("bad.jpg", b"not_an_image", "image/jpeg")})
    assert r_bad.status_code == 400 and r_bad.json()["error"]["code"] == "INVALID_IMAGE"

    # Unsupported BMP format -> 415
    bmp_buf = io.BytesIO()
    Image.new("RGB", (32, 32)).save(bmp_buf, format="BMP")
    r_bmp = client.post("/api/v1/detect", files={"image": ("x.bmp", bmp_buf.getvalue(), "image/bmp")})
    assert r_bmp.status_code == 415 and r_bmp.json()["error"]["code"] == "UNSUPPORTED_IMAGE_FORMAT"

    # Oversized upload -> 413
    r_big = client.post("/api/v1/detect", files={"image": ("big.jpg", b"x" * 70_000, "image/jpeg")})
    assert r_big.status_code == 413 and r_big.json()["error"]["code"] == "FILE_TOO_LARGE"

    # Invalid confidence -> 422
    r_conf = client.post(
        "/api/v1/detect",
        files={"image": ("ok.jpg", _make_jpeg_bytes(64, 64), "image/jpeg")},
        data={"confidence": "0.99"},
    )
    assert r_conf.status_code == 422 and r_conf.json()["error"]["code"] == "INVALID_CONFIGURATION"

    # Invalid profile -> 422
    r_prof = client.post(
        "/api/v1/detect",
        files={"image": ("ok.jpg", _make_jpeg_bytes(64, 64), "image/jpeg")},
        data={"profile": "ultra_fake"},
    )
    assert r_prof.status_code == 422

    # Missing file -> 422
    assert client.post("/api/v1/detect").status_code == 422


def test_rate_limiting_exempts_health(tmp_path: Path) -> None:
    client, _ = _make_test_client(tmp_path, rate_limit=2)
    payload = _make_jpeg_bytes(64, 64)
    assert client.post("/api/v1/detect", files={"image": ("a.jpg", payload, "image/jpeg")}).status_code == 200
    assert client.post("/api/v1/detect", files={"image": ("b.jpg", payload, "image/jpeg")}).status_code == 200
    r_lim = client.post("/api/v1/detect", files={"image": ("c.jpg", payload, "image/jpeg")})
    assert r_lim.status_code == 429 and r_lim.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
    # Health probes remain exempt
    assert client.get("/health").status_code == 200
    assert client.get("/health/live").status_code == 200


@pytest.mark.anyio
async def test_concurrency_manager_rejects_overload_and_releases_on_error() -> None:
    mgr = InferenceConcurrencyManager(max_concurrent=1, max_waiting=0)

    def _slow():
        time.sleep(0.15)
        return "ok"

    def _boom():
        raise RuntimeError("boom")

    import asyncio

    t1 = asyncio.create_task(mgr.run(_slow))
    await asyncio.sleep(0.02)
    with pytest.raises(ServerBusyError):
        await mgr.run(_slow)
    assert await t1 == "ok"

    with pytest.raises(RuntimeError):
        await mgr.run(_boom)
    # Slot cleanly released after exception!
    assert await mgr.run(lambda: "recovered") == "recovered"
    mgr.shutdown(wait=True)
