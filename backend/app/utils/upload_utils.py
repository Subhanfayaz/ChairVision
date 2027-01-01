"""Streaming upload reader with strict byte-size enforcement and safe filename handling."""

from __future__ import annotations

from fastapi import UploadFile

from app.core.error_handlers import APIError

_CHUNK_SIZE = 65536  # 64 KB


async def read_upload_bytes_safely(
    upload: UploadFile,
    *,
    max_file_bytes: int,
) -> bytes:
    """Read an uploaded file in bounded chunks without trusting extension/MIME/filename.

    Never uses ``upload.filename`` for filesystem access and never buffers an
    arbitrarily large upload into memory.
    """
    if upload is None:
        raise APIError(
            "Missing required multipart field 'image'.",
            code="EMPTY_FILE",
            status_code=400,
        )

    chunks = []
    total = 0
    try:
        while True:
            chunk = await upload.read(_CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            if total > max_file_bytes:
                max_mb = max_file_bytes / (1024 * 1024)
                raise APIError(
                    f"Uploaded image exceeds maximum allowed size of {max_mb:.0f} MB.",
                    code="FILE_TOO_LARGE",
                    status_code=413,
                )
            chunks.append(chunk)
    finally:
        await upload.close()

    if total == 0:
        raise APIError(
            "The uploaded image file is empty.",
            code="EMPTY_FILE",
            status_code=400,
        )
    return b"".join(chunks)
