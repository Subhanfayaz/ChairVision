"""Thread-safe, reusable YOLO11n model loader and device manager.

Designed for both local Apple Silicon development (MPS with controlled CPU
fallback) and portable cloud deployment on CPU (e.g., Railway).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from app.core.config import DEFAULT_WEIGHTS_PATH, DetectionDefaults, DevicePreference
from app.core.exceptions import DetectionError, ModelLoadError


def _is_mps_available() -> bool:
    try:
        return bool(torch.backends.mps.is_built() and torch.backends.mps.is_available())
    except Exception:
        return False


def synchronize_device(device: str) -> None:
    """Synchronize asynchronous GPU execution (MPS/CUDA) for accurate timing."""
    if device == "mps":
        try:
            if torch.backends.mps.is_built() and torch.backends.mps.is_available():
                torch.mps.synchronize()
        except Exception:
            pass
    elif device == "cuda":
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass


@dataclass(frozen=True)
class ModelPredictionOutput:
    """Raw output and timing metadata returned by a single model prediction."""

    results: Any
    actual_device: str
    inference_time_ms: float
    is_cold_start: bool
    fallback_used: bool
    warning: Optional[str] = None


class ModelService:
    """Loads YOLO11n once, verifies COCO chair class, and runs thread-safe inference."""

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        chair_class_id: int = DetectionDefaults.coco_chair_class_id,
        chair_class_name: str = DetectionDefaults.chair_class_name,
        model_factory: Optional[Any] = None,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path else Path(DEFAULT_WEIGHTS_PATH)
        self.expected_chair_class_id = chair_class_id
        self.expected_chair_class_name = chair_class_name
        self._model_factory = model_factory

        self._lock = threading.RLock()
        self._model: Optional[Any] = None
        self._chair_class_id: Optional[int] = None
        self._init_time_ms: Optional[float] = None
        self._cold_inference_time_ms: Optional[float] = None
        self._warm_inference_times_ms: List[float] = []
        self._warmed_devices: set[str] = set()
        self._active_device: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def chair_class_id(self) -> int:
        if self._chair_class_id is None:
            self.load()
        assert self._chair_class_id is not None
        return self._chair_class_id

    @property
    def init_time_ms(self) -> Optional[float]:
        return self._init_time_ms

    @property
    def cold_inference_time_ms(self) -> Optional[float]:
        return self._cold_inference_time_ms

    @property
    def last_warm_inference_time_ms(self) -> Optional[float]:
        return self._warm_inference_times_ms[-1] if self._warm_inference_times_ms else None

    @property
    def active_device(self) -> Optional[str]:
        return self._active_device

    @staticmethod
    def mps_available() -> bool:
        return _is_mps_available()

    @staticmethod
    def resolve_device(preference: DevicePreference = DevicePreference.AUTO) -> Tuple[str, Optional[str]]:
        """Resolve requested device preference to ('mps' | 'cpu') and optional warning."""
        if isinstance(preference, str):
            try:
                preference = DevicePreference(preference.lower())
            except ValueError as exc:
                raise DetectionError(
                    f"Unsupported device preference '{preference}'. Use auto, cpu, or mps."
                ) from exc

        if preference == DevicePreference.CPU:
            return "cpu", None
        if preference == DevicePreference.MPS:
            if _is_mps_available():
                return "mps", None
            return (
                "cpu",
                "Requested MPS device is unavailable in this environment; falling back to CPU.",
            )
        # AUTO: prefer Apple MPS when available, else CPU.
        return ("mps", None) if _is_mps_available() else ("cpu", None)

    def load(self) -> Any:
        """Load the pretrained YOLO11n model once without re-downloading weights."""
        with self._lock:
            if self._model is not None:
                return self._model

            if not self.weights_path.exists() or not self.weights_path.is_file():
                raise ModelLoadError(
                    f"YOLO11n weights not found at '{self.weights_path}'. "
                    "Automatic download is disabled in ModelService to prevent "
                    "re-downloading existing weights or unintended network calls."
                )

            t0 = time.perf_counter()
            try:
                if self._model_factory is not None:
                    model = self._model_factory(str(self.weights_path))
                else:
                    from ultralytics import YOLO

                    model = YOLO(str(self.weights_path))
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load YOLO11n model from '{self.weights_path}': {exc}"
                ) from exc

            # Verify chair class metadata
            names = getattr(model, "names", None)
            if not isinstance(names, dict) or not names:
                raise ModelLoadError("Loaded model does not expose class-name metadata ('names').")

            chair_id = self._verify_chair_class(names)
            self._model = model
            self._chair_class_id = chair_id
            self._init_time_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            return self._model

    def _verify_chair_class(self, names: Dict[Any, str]) -> int:
        if (
            self.expected_chair_class_id in names
            and str(names[self.expected_chair_class_id]).lower()
            == self.expected_chair_class_name.lower()
        ):
            return int(self.expected_chair_class_id)

        for cid, cname in names.items():
            if str(cname).lower() == self.expected_chair_class_name.lower():
                return int(cid)

        raise ModelLoadError(
            f"Model metadata does not contain expected class '{self.expected_chair_class_name}' "
            f"(expected ID {self.expected_chair_class_id})."
        )

    def warmup(
        self,
        device_preference: DevicePreference = DevicePreference.AUTO,
        imgsz: int = 640,
    ) -> Tuple[str, float, Optional[str]]:
        """Run a synthetic blank warm-up pass and record cold-start latency."""
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        out = self.predict(
            image_bgr=dummy,
            conf=0.25,
            iou=0.45,
            imgsz=imgsz,
            max_det=10,
            device_preference=device_preference,
        )
        return out.actual_device, out.inference_time_ms, out.warning

    def predict(
        self,
        image_bgr: np.ndarray,
        *,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        max_det: int = 300,
        device_preference: DevicePreference = DevicePreference.AUTO,
    ) -> ModelPredictionOutput:
        """Run thread-safe chair-only YOLO11n inference with controlled MPS->CPU fallback."""
        with self._lock:
            model = self.load()
            chair_cid = self._chair_class_id
            assert chair_cid is not None

            target_device, warning = self.resolve_device(device_preference)
            fallback_used = warning is not None
            is_cold = target_device not in self._warmed_devices

            try:
                results, elapsed_ms = self._invoke_model(
                    model, image_bgr, chair_cid, conf, iou, imgsz, max_det, target_device
                )
                actual_device = target_device
            except Exception as exc:
                if target_device == "mps":
                    fallback_used = True
                    warning = (
                        f"MPS inference failed ({exc}); fell back to CPU inference."
                    )
                    actual_device = "cpu"
                    is_cold = actual_device not in self._warmed_devices
                    try:
                        results, elapsed_ms = self._invoke_model(
                            model,
                            image_bgr,
                            chair_cid,
                            conf,
                            iou,
                            imgsz,
                            max_det,
                            actual_device,
                        )
                    except Exception as cpu_exc:
                        raise DetectionError(
                            f"YOLO11n inference failed on both MPS and CPU: {cpu_exc}"
                        ) from cpu_exc
                else:
                    raise DetectionError(
                        f"YOLO11n inference failed on device '{target_device}': {exc}"
                    ) from exc

            self._active_device = actual_device
            if is_cold:
                self._warmed_devices.add(actual_device)
                if self._cold_inference_time_ms is None:
                    self._cold_inference_time_ms = elapsed_ms
            else:
                self._warm_inference_times_ms.append(elapsed_ms)

            return ModelPredictionOutput(
                results=results,
                actual_device=actual_device,
                inference_time_ms=elapsed_ms,
                is_cold_start=is_cold,
                fallback_used=fallback_used,
                warning=warning,
            )

    @staticmethod
    def _invoke_model(
        model: Any,
        image_bgr: np.ndarray,
        chair_class_id: int,
        conf: float,
        iou: float,
        imgsz: int,
        max_det: int,
        device: str,
    ) -> Tuple[Any, float]:
        synchronize_device(device)
        t0 = time.perf_counter()
        results = model.predict(
            source=image_bgr,
            classes=[chair_class_id],
            conf=float(conf),
            iou=float(iou),
            imgsz=int(imgsz),
            max_det=int(max_det),
            device=device,
            verbose=False,
        )
        synchronize_device(device)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return results, elapsed_ms

    def get_status(self) -> Dict[str, Any]:
        """Return portable diagnostic status for health checks and reports."""
        with self._lock:
            return {
                "loaded": self.is_loaded,
                "weights_path": str(self.weights_path),
                "chair_class_id": self._chair_class_id,
                "active_device": self._active_device,
                "mps_available": self.mps_available(),
                "init_time_ms": self._init_time_ms,
                "cold_inference_time_ms": self._cold_inference_time_ms,
                "last_warm_inference_time_ms": self.last_warm_inference_time_ms,
                "warmed_devices": sorted(self._warmed_devices),
            }
