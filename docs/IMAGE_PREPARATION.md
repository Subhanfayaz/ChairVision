# ChairVision — Client Image Preparation Pipeline (Phase 6)

This document details how [`ImagePreparationService`](../mobile/lib/app/data/services/image_preparation_service.dart) prepares iPhone and Android photographs for upload to the FastAPI backend without sacrificing small/distant chair detail.

---

## 1. Backend Compatibility Limits

Verified against Phase 5 backend configuration (`GET /api/v1/capabilities`):

- **Accepted formats:** `JPEG`, `PNG`, `WEBP`
- **Maximum upload size:** `15 MB` (`15,728,640` bytes)
- **Maximum decoded pixels:** `25 MP` (`25,000,000` pixels)
- **Unsupported directly on backend:** `HEIC`, `HEIF`, and multi-frame `MPO` (common on iPhones)

---

## 2. Why Native Resolution Is Preserved

Phase 4 ablations showed that **native-resolution overlapping tiling** detects significantly more small and distant chairs than downscaling full-resolution images to `640` or `1280` pixels prior to tiling (e.g., `82` vs. `54` predicted chairs on `classroom_01.jpg`, unverified). Therefore, ChairVision:

- **Does NOT** automatically resize photos to `640` or `1280` before uploading.
- Only compresses/resizes when required to convert unsupported formats (`HEIC`/`HEIF`/`MPO`), strip metadata/normalize EXIF, or fit inside the `15 MB` / `25 MP` backend caps.

---

## 3. Magic-Byte Format Detection

Rather than trusting file extensions or OS MIME hints, `ImagePreparationService` inspects the actual file header bytes:

- **JPEG:** `FF D8 FF` (note: further scanned for multi-picture `MPO` markers where applicable)
- **PNG:** `89 50 4E 47 0D 0A 1A 0A`
- **WEBP:** `RIFF....WEBP`
- **HEIC / HEIF:** ISO BMFF `ftyp` box with brands such as `heic`, `heix`, `hevc`, `hevx`, `mif1`, `msf1`

After any conversion, output **magic bytes are re-verified** so a renamed non-JPEG file is never silently uploaded.

---

## 4. Conversion & Size-Fitting Strategy

1. **Directly supported (`JPEG` / `PNG` / `WEBP`) under `15 MB` and `≤ 25 MP`:** Kept cleanly (normalized only if EXIF orientation or format requires conversion).
2. **iPhone `HEIC` / `HEIF` / `MPO`:** Converted natively via `flutter_image_compress` (uses Apple ImageIO/CoreGraphics on iOS) to single-frame standard **JPEG**:
   - `autoCorrectionAngle: true` (bakes EXIF orientation into pixel data)
   - `keepExif: false` (strips GPS/device metadata)
   - Conservative quality ladder starting at `q = 92`, stepping to `q = 85`, then `q = 78` if the file still exceeds `15 MB`.
3. **Oversized pixel dimensions (`> 25 MP`) or file still `> 15 MB` after quality ladder:** Aspect-ratio-preserving downscale only to the minimum scale factor needed to satisfy backend caps.
4. **Temporary file hygiene:** Intermediate converted files live in the OS temporary directory and are deleted when replaced or no longer needed.
5. **Graceful errors:** Unreadable, empty, or corrupted files fail early with clear user-facing errors before any network upload occurs.
