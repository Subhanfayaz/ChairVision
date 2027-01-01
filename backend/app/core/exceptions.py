"""Custom exceptions for ChairVision image validation and preprocessing."""

from __future__ import annotations


class ChairVisionError(Exception):
    """Base exception for ChairVision backend errors."""

    def __init__(self, message: str, *, code: str = "CHAIRVISION_ERROR") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class ImageValidationError(ChairVisionError):
    """Base exception for invalid or unsupported image inputs."""

    def __init__(self, message: str, *, code: str = "INVALID_IMAGE") -> None:
        super().__init__(message, code=code)


class EmptyImageError(ImageValidationError):
    """Raised when an uploaded payload or file is empty."""

    def __init__(self, message: str = "Image payload is empty.") -> None:
        super().__init__(message, code="EMPTY_IMAGE")


class UnsupportedImageFormatError(ImageValidationError):
    """Raised when an image format is not in the supported allowlist."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="UNSUPPORTED_FORMAT")


class ImageTooLargeError(ImageValidationError):
    """Raised when file size exceeds the maximum allowed upload size."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="FILE_TOO_LARGE")


class ImageDimensionsError(ImageValidationError):
    """Raised when decoded image dimensions exceed allowed limits or are invalid."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="INVALID_DIMENSIONS")


class CorruptedImageError(ImageValidationError):
    """Raised when an image file is truncated, unreadable, or corrupted."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="CORRUPTED_IMAGE")


class PreprocessingError(ChairVisionError):
    """Raised when a DIP preprocessing step fails unexpectedly."""

    def __init__(self, message: str, *, code: str = "PREPROCESSING_ERROR") -> None:
        super().__init__(message, code=code)


class ModelLoadError(ChairVisionError):
    """Raised when loading or initializing the YOLO model fails."""

    def __init__(self, message: str, *, code: str = "MODEL_LOAD_ERROR") -> None:
        super().__init__(message, code=code)


class DetectionError(ChairVisionError):
    """Raised when chair detection configuration or inference fails."""

    def __init__(self, message: str, *, code: str = "DETECTION_ERROR") -> None:
        super().__init__(message, code=code)


class EvaluationError(ChairVisionError):
    """Raised when ground-truth or evaluation inputs are invalid."""

    def __init__(self, message: str, *, code: str = "EVALUATION_ERROR") -> None:
        super().__init__(message, code=code)
