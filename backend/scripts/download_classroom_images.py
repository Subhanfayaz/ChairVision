"""Automatically collect real classroom, chair, and negative test photographs.

Sources:
1. Candidate public university / web URLs specified for Phase 3 testing.
2. Wikimedia Commons MediaWiki API (returns verified direct URLs, license,
   attribution, and source page URLs).

Validates every download (HTTP status, non-HTML content, size <= 15 MB,
<= 25 MP, Pillow full decode, SHA-256 deduplication, and perceptual aHash
near-duplicate filtering) and writes:
- backend/test_images/classrooms/classroom_01.<ext> ... classroom_20.<ext>
- backend/test_images/classrooms/sources.json
- backend/test_images/classrooms/ground_truth.json
- backend/test_images/negative/negative_01.<ext> ... negative_05.<ext>
- backend/test_images/negative/sources.json
- backend/test_images/negative/ground_truth.json
- backend/results/classroom_contact_sheet.jpg
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.core.config import ValidationConfig
from app.core.exceptions import ChairVisionError
from app.utils.image_validator import validate_and_decode_bytes

USER_AGENT = "ChairVisionAcademicDIP/1.0 (https://api.openverse.org; university DIP project)"
OPENVERSE_API = "https://api.openverse.org/v1/images/"
FLICKR_FEED_URL = "https://www.flickr.com/services/feeds/photos_public.gne"
WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"

FORMAT_TO_EXT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}

# Unverified candidate URLs provided in the Phase 3 prompt (tried first).
CANDIDATE_URLS: List[Dict[str, str]] = [
    {
        "url": "https://it.gwu.edu/sites/g/files/zaxdzs5486/files/classroom_images/01.FNGR%20221%20student.jpg",
        "source_website": "George Washington University IT",
        "scene_category": "university_classroom_student_view",
        "chair_type": "tablet_arm_or_classroom_chair",
        "license": "University website (verify rights before redistribution)",
    },
    {
        "url": "https://rooms.app.it.osu.edu/156-02-0210-rear.jpg",
        "source_website": "Ohio State University Classroom Directory",
        "scene_category": "university_classroom_rear_view",
        "chair_type": "classroom_chair_with_desk",
        "license": "University website (verify rights before redistribution)",
    },
    {
        "url": "https://cmumoney.cmu.edu.tw/sites/default/files/space/hz70.jpg",
        "source_website": "China Medical University Taiwan",
        "scene_category": "university_classroom",
        "chair_type": "classroom_chair",
        "license": "University website (verify rights before redistribution)",
    },
    {
        "url": "https://classrooms.ucsb.edu/sites/default/files/2023-03/BREN-3526-Slide2.jpg",
        "source_website": "UC Santa Barbara Classrooms",
        "scene_category": "university_classroom_front_or_side",
        "chair_type": "classroom_chair_with_desk",
        "license": "University website (verify rights before redistribution)",
    },
    {
        "url": "https://cache.careers360.mobi/media/colleges/social-media/media-gallery/54899/2023/10/26/Classroom%20of%20Southwestern%20University%20PHINMA%20Cebu%20City_Classroom.webp",
        "source_website": "Careers360 Gallery",
        "scene_category": "university_classroom",
        "chair_type": "classroom_chair",
        "license": "Web gallery (verify rights before redistribution)",
    },
]

# Broader Openverse queries minimize API calls (respects anonymous rate limits).
CLASSROOM_QUERIES: List[Tuple[str, str, str]] = [
    ("classroom chairs", "university_classroom", "classroom_chair_with_desk"),
    ("lecture hall auditorium", "auditorium_seating", "auditorium_fixed_seat"),
    ("plastic wooden metal chairs room", "mixed_chairs", "mixed_or_folding_chair"),
    ("office conference chairs", "office_chairs", "office_chair"),
]

# Negative image queries (scenes expected to have NO visible chairs).
NEGATIVE_QUERIES: List[Tuple[str, str]] = [
    ("empty corridor hallway", "empty_corridor"),
    ("empty gymnasium basketball court", "empty_gymnasium"),
    ("empty brick wall", "empty_outdoor_wall"),
]

# Skip titles/descriptions likely containing people, artwork, diagrams, or wrong subject.
EXCLUDE_KEYWORDS = {
    "student", "students", "people", "person", "professor", "teacher", "lecturer",
    "audience", "crowd", "group", "portrait", "children", "pupil", "pupils", "boys",
    "girls", "man ", "woman ", "class in ", "speaking", "ceremony", "graduation",
    "painting", "drawing", "sketch", "diagram", "illustration", "logo", "icon",
    "blueprint", "floor plan", "floorplan", "map ", "poster", "cartoon", "svg",
    "historical", "190", "191", "192", "193", "194", "195", "196", "197", "189",
    "museum", "ruin", "abandoned",
}

NEGATIVE_EXCLUDE_KEYWORDS = {
    "chair", "chairs", "seat", "seats", "seating", "bench", "benches", "sofa",
    "couch", "stool", "stools", "desk", "desks", "table", "classroom", "lecture",
    "auditorium", "cafe", "restaurant", "office", "student", "people", "person",
    "crowd", "portrait", "painting", "drawing", "diagram", "map", "logo", "190",
    "191", "192", "193", "194", "195", "196",
}


def _strip_html(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", unescape(cleaned)).strip()


def _compute_ahash(image_bgr: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Compute a 64-bit perceptual average hash for near-duplicate detection."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    avg = float(np.mean(small))
    return (small >= avg).flatten()


def _hamming_distance(h1: np.ndarray, h2: np.ndarray) -> int:
    return int(np.count_nonzero(h1 != h2))


def _download_bytes(
    session: requests.Session,
    url: str,
    max_bytes: int,
    timeout: Tuple[int, int] = (10, 25),
    retries: int = 2,
) -> Tuple[Optional[bytes], Optional[str], Optional[str]]:
    """Fetch raw bytes with retries, redirect support, and HTML/size guards."""
    last_error = "unknown error"
    for attempt in range(retries + 1):
        try:
            resp = session.get(url, timeout=timeout, stream=True, allow_redirects=True)
            if resp.status_code != 200:
                last_error = f"HTTP {resp.status_code}"
                if resp.status_code in (401, 403, 404, 410):
                    resp.close()
                    break
                resp.close()
                time.sleep(0.8 * (attempt + 1))
                continue

            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ctype or "application/json" in ctype or "text/plain" in ctype:
                resp.close()
                return None, ctype, f"Rejected non-image Content-Type: {ctype}"

            clen_header = resp.headers.get("Content-Length")
            if clen_header and clen_header.isdigit() and int(clen_header) > max_bytes:
                resp.close()
                return None, ctype, f"Content-Length {clen_header} exceeds {max_bytes} bytes"

            chunks: List[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    resp.close()
                    return None, ctype, f"Stream exceeded max size {max_bytes} bytes"
                chunks.append(chunk)
            resp.close()

            data = b"".join(chunks)
            # Detect HTML disguised with wrong MIME header.
            head = data[:256].lstrip().lower()
            if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
                return None, ctype, "HTML document disguised as image"
            return data, ctype, None
        except requests.RequestException as exc:
            last_error = str(exc)
            if attempt < retries:
                time.sleep(0.8 * (attempt + 1))
    return None, None, last_error


FLICKR_CLASSROOM_QUERIES: List[Tuple[str, str, str]] = [
    ("empty,classroom", "university_classroom", "classroom_chair_with_desk"),
    ("lecture,hall,seats", "auditorium_seating", "auditorium_fixed_seat"),
    ("auditorium,chairs", "auditorium_seating", "auditorium_fixed_seat"),
    ("classroom,chairs", "classroom_chairs", "mixed_classroom_chair"),
    ("plastic,chairs,room", "plastic_chairs", "plastic_chair"),
    ("wooden,chairs,desks", "wooden_chairs", "wooden_chair"),
    ("folding,chairs,stack", "overlapping_chairs", "folding_or_metal_chair"),
    ("seminar,room,chairs", "seminar_room", "metal_or_plastic_chair"),
    ("conference,room,chairs", "office_chairs", "office_chair"),
    ("office,chair,desk", "office_chairs", "office_chair"),
]

FLICKR_NEGATIVE_QUERIES: List[Tuple[str, str]] = [
    ("empty,hallway", "empty_corridor"),
    ("empty,corridor", "empty_corridor"),
    ("basketball,court,empty", "empty_gymnasium"),
    ("brick,wall,texture", "empty_outdoor_wall"),
    ("empty,parking,garage", "empty_parking_garage"),
]


def _search_flickr_feed(
    session: requests.Session,
    tags: str,
    limit: int = 20,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Query Flickr's unauthenticated public JSON feed for real photographs."""
    params = {
        "format": "json",
        "nojsoncallback": "1",
        "tags": tags,
        "tagmode": "all",
    }
    try:
        resp = session.get(FLICKR_FEED_URL, params=params, timeout=(10, 20))
        if resp.status_code != 200:
            return [], f"Flickr feed HTTP {resp.status_code}"
        payload = resp.json()
    except Exception as exc:
        return [], f"Flickr feed error: {exc}"

    items: List[Dict[str, Any]] = []
    for entry in (payload.get("items") or [])[:limit]:
        media_url = str((entry.get("media") or {}).get("m") or "").strip()
        if not media_url:
            continue
        # Upgrade Flickr thumbnail (_m.jpg) to large (_b.jpg, 1024px) or medium (_c.jpg, 800px)
        high_url = re.sub(r"_m(\.(?:jpg|jpeg|png|webp))$", r"_b\1", media_url, flags=re.IGNORECASE)
        author_raw = str(entry.get("author") or "")
        m_author = re.search(r'"([^"]+)"', author_raw)
        author = m_author.group(1) if m_author else (author_raw or None)
        items.append(
            {
                "title": str(entry.get("title") or ""),
                "description": f"{entry.get('tags', '')} {_strip_html(str(entry.get('description') or ''))[:240]}",
                "source_website": "Flickr Public Feed",
                "source_page_url": str(entry.get("link") or high_url),
                "url": high_url,
                "fallback_url": re.sub(r"_m(\.(?:jpg|jpeg|png|webp))$", r"_c\1", media_url, flags=re.IGNORECASE),
                "artist": author,
                "license": "Flickr public feed (verify license on source page before redistribution)",
            }
        )
    return items, None


def _search_openverse(
    session: requests.Session,
    query: str,
    limit: int = 20,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Query Openverse API for licensed real photographs with attribution metadata."""
    params = {
        "q": query,
        "page_size": str(limit),
        "category": "photograph",
        "size": "medium,large",
        "mature": "false",
    }
    resp = None
    last_err = "unknown"
    for attempt in range(3):
        try:
            resp = session.get(OPENVERSE_API, params=params, timeout=(10, 20))
            if resp.status_code == 429:
                last_err = "Openverse HTTP 429"
                wait = 3.0 * (attempt + 1)
                time.sleep(wait)
                continue
            if resp.status_code != 200:
                return [], f"Openverse HTTP {resp.status_code}"
            break
        except Exception as exc:
            last_err = f"Openverse error: {exc}"
            time.sleep(2.0)
            resp = None
    if resp is None or resp.status_code != 200:
        return [], last_err
    payload = resp.json()

    items: List[Dict[str, Any]] = []
    for row in payload.get("results", []):
        direct_url = str(row.get("url") or "").strip()
        if not direct_url:
            continue
        # Skip Wikimedia direct host when DNS is blocked locally to save timeouts.
        host = urlparse(direct_url).netloc.lower()
        if "wikimedia.org" in host or "wikipedia.org" in host:
            continue
        w = int(row.get("width") or 0)
        h = int(row.get("height") or 0)
        if w and h and (w < 600 or h < 400):
            continue
        lic = str(row.get("license") or "").upper()
        lic_ver = str(row.get("license_version") or "").strip()
        license_label = f"CC {lic} {lic_ver}".strip() if lic else None
        creator = str(row.get("creator") or "").strip() or None
        tags = " ".join(str(t.get("name", "")) for t in (row.get("tags") or []))
        items.append(
            {
                "title": str(row.get("title") or ""),
                "description": tags,
                "source_website": f"Openverse ({row.get('source') or host})",
                "source_page_url": str(row.get("foreign_landing_url") or direct_url),
                "url": direct_url,
                "artist": creator,
                "license": license_label,
                "width": w,
                "height": h,
                "size_bytes": 0,
            }
        )
    return items, None


def _search_wikimedia(
    session: requests.Session,
    query: str,
    limit: int = 12,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Query Wikimedia Commons API for real photograph files with license metadata."""
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": "6",  # File namespace
        "gsrlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": "1600",
    }
    try:
        resp = session.get(WIKIMEDIA_API, params=params, timeout=(8, 12))
        if resp.status_code != 200:
            return [], f"Wikimedia HTTP {resp.status_code}"
        payload = resp.json()
    except Exception as exc:
        return [], f"Wikimedia error: {exc}"

    pages = payload.get("query", {}).get("pages", {})
    items: List[Dict[str, Any]] = []
    for page in sorted(pages.values(), key=lambda p: p.get("index", 999)):
        title = str(page.get("title", ""))
        info_list = page.get("imageinfo") or []
        if not info_list:
            continue
        info = info_list[0]
        mime = str(info.get("mime", "")).lower()
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        w = int(info.get("width", 0))
        h = int(info.get("height", 0))
        if w < 640 or h < 420:
            continue
        extmeta = info.get("extmetadata") or {}
        artist = _strip_html(str(extmeta.get("Artist", {}).get("value", ""))) or None
        license_name = _strip_html(str(extmeta.get("LicenseShortName", {}).get("value", ""))) or None
        desc = _strip_html(str(extmeta.get("ImageDescription", {}).get("value", "")))
        direct_url = info.get("url", "")
        size_bytes = int(info.get("size", 0))
        megapixels = (w * h) / 1_000_000.0
        if (size_bytes > 15 * 1024 * 1024 or megapixels > 25.0) and info.get("thumburl"):
            direct_url = info["thumburl"]

        if not direct_url:
            continue

        items.append(
            {
                "title": title,
                "description": desc,
                "source_website": "Wikimedia Commons",
                "source_page_url": info.get("descriptionurl", ""),
                "url": direct_url,
                "artist": artist,
                "license": license_name,
                "width": w,
                "height": h,
                "size_bytes": size_bytes,
            }
        )
    return items, None


def _title_allowed(title: str, desc: str, exclude_set: set[str]) -> bool:
    combined = f"{title} {desc}".lower()
    return not any(kw in combined for kw in exclude_set)


def _create_contact_sheet(
    records: List[Dict[str, Any]],
    image_dir: Path,
    output_path: Path,
    cols: int = 4,
    tile_w: int = 380,
    tile_h: int = 240,
) -> Optional[Path]:
    """Render a labeled contact sheet grid of downloaded images."""
    if not records:
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header_h = 46
    rows = (len(records) + cols - 1) // cols
    sheet = np.full((rows * (tile_h + header_h), cols * tile_w, 3), 26, dtype=np.uint8)

    for idx, rec in enumerate(records):
        r = idx // cols
        c = idx % cols
        y0 = r * (tile_h + header_h)
        x0 = c * tile_w
        img_path = image_dir / rec["filename"]
        try:
            with Image.open(img_path) as pil_img:
                pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
                rgb = np.asarray(pil_img, dtype=np.uint8)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            continue

        ih, iw = bgr.shape[:2]
        scale = min(tile_w / max(1, iw), tile_h / max(1, ih))
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)

        tile = np.full((tile_h, tile_w, 3), 18, dtype=np.uint8)
        ty = (tile_h - nh) // 2
        tx = (tile_w - nw) // 2
        tile[ty : ty + nh, tx : tx + nw] = resized

        sheet[y0 : y0 + header_h, x0 : x0 + tile_w] = (38, 38, 38)
        label1 = f"{rec['filename']} ({rec['width']}x{rec['height']})"
        label2 = f"{rec['scene_category']} | {rec.get('source_website', '')[:28]}"
        cv2.putText(sheet, label1, (x0 + 8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(sheet, label2, (x0 + 8, y0 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (185, 215, 230), 1, cv2.LINE_AA)
        sheet[y0 + header_h : y0 + header_h + tile_h, x0 : x0 + tile_w] = tile

    cv2.imwrite(str(output_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return output_path


def _write_manifests(
    target_dir: Path,
    records: List[Dict[str, Any]],
    failed: List[Dict[str, Any]],
) -> None:
    sources_path = target_dir / "sources.json"
    sources_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_images": len(records),
        "images": records,
        "failed_downloads": failed,
    }
    sources_path.write_text(json.dumps(sources_payload, indent=2), encoding="utf-8")

    gt_path = target_dir / "ground_truth.json"
    gt_entries = []
    for rec in records:
        gt_entries.append(
            {
                "filename": rec["filename"],
                "actual_count": None,
                "verification_status": "unverified",
                "bounding_boxes": [],
                "notes": (
                    "Initially unverified; ground-truth count must be independently "
                    "verified rather than derived from model predictions."
                ),
            }
        )
    gt_payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "matching_iou_threshold": 0.50,
        "entries": gt_entries,
    }
    gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")


def _try_save_image(
    session: requests.Session,
    candidate: Dict[str, Any],
    dest_dir: Path,
    prefix: str,
    next_index: int,
    seen_sha256: set[str],
    seen_ahashes: List[Tuple[str, np.ndarray]],
    val_cfg: ValidationConfig,
    is_negative: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Attempt to download, validate, deduplicate, and save a single photograph."""
    url = candidate["url"]
    data, ctype, err = _download_bytes(session, url, max_bytes=val_cfg.max_file_size_bytes)
    if data is None:
        return None, {"url": url, "source_website": candidate.get("source_website"), "reason": err}

    sha = hashlib.sha256(data).hexdigest()
    if sha in seen_sha256:
        return None, {"url": url, "source_website": candidate.get("source_website"), "reason": "Duplicate SHA-256"}

    try:
        validated = validate_and_decode_bytes(data, config=val_cfg)
    except ChairVisionError as exc:
        return None, {"url": url, "source_website": candidate.get("source_website"), "reason": f"{exc.code}: {exc.message}"}

    # Reject very tiny images for real classroom testing
    if validated.width < 480 or validated.height < 320:
        return None, {
            "url": url,
            "source_website": candidate.get("source_website"),
            "reason": f"Resolution too low ({validated.width}x{validated.height})",
        }

    # Near-duplicate check via 64-bit aHash
    ahash = _compute_ahash(validated.image_bgr)
    for existing_name, existing_hash in seen_ahashes:
        if _hamming_distance(ahash, existing_hash) <= 5:
            return None, {
                "url": url,
                "source_website": candidate.get("source_website"),
                "reason": f"Near-duplicate of {existing_name}",
            }

    ext = FORMAT_TO_EXT.get(validated.image_format, ".jpg")
    filename = f"{prefix}_{next_index:02d}{ext}"
    out_path = dest_dir / filename
    out_path.write_bytes(data)

    seen_sha256.add(sha)
    seen_ahashes.append((filename, ahash))

    record = {
        "filename": filename,
        "source_website": candidate.get("source_website") or urlparse(url).netloc,
        "source_page_url": candidate.get("source_page_url") or url,
        "direct_image_url": url,
        "photographer_or_attribution": candidate.get("artist"),
        "license": candidate.get("license"),
        "download_date": datetime.now(timezone.utc).isoformat(),
        "width": validated.width,
        "height": validated.height,
        "file_size_bytes": len(data),
        "format": validated.image_format,
        "content_type": ctype,
        "sha256": sha,
        "scene_category": candidate.get("scene_category", "negative" if is_negative else "classroom"),
        "chair_type": None if is_negative else candidate.get("chair_type"),
        "ground_truth_chair_count": None,
        "exif_orientation": validated.exif_orientation,
        "warnings": validated.warnings,
    }
    return record, None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download real classroom and negative test images for ChairVision Phase 3."
    )
    parser.add_argument("--target-classrooms", type=int, default=20)
    parser.add_argument("--target-negative", type=int, default=5)
    parser.add_argument("--classroom-dir", type=Path, default=_BACKEND_DIR / "test_images" / "classrooms")
    parser.add_argument("--negative-dir", type=Path, default=_BACKEND_DIR / "test_images" / "negative")
    parser.add_argument(
        "--contact-sheet",
        type=Path,
        default=_BACKEND_DIR / "results" / "classroom_contact_sheet.jpg",
    )
    parser.add_argument("--skip-candidates", action="store_true")
    parser.add_argument("--keep-existing", action="store_true", help="Preserve existing downloaded images and append new ones.")
    args = parser.parse_args()

    args.classroom_dir.mkdir(parents=True, exist_ok=True)
    args.negative_dir.mkdir(parents=True, exist_ok=True)

    seen_sha256: set[str] = set()
    seen_ahashes: List[Tuple[str, np.ndarray]] = []
    classroom_records: List[Dict[str, Any]] = []
    classroom_failed: List[Dict[str, Any]] = []

    if args.keep_existing:
        src_file = args.classroom_dir / "sources.json"
        if src_file.exists():
            old_payload = json.loads(src_file.read_text(encoding="utf-8"))
            for rec in old_payload.get("images", []):
                p = args.classroom_dir / rec["filename"]
                if p.exists():
                    classroom_records.append(rec)
                    seen_sha256.add(rec["sha256"])
                    try:
                        img_arr = cv2.imread(str(p))
                        if img_arr is not None:
                            seen_ahashes.append((rec["filename"], _compute_ahash(img_arr)))
                    except Exception:
                        pass
            classroom_failed.extend(old_payload.get("failed_downloads", []))
        print(f"Kept {len(classroom_records)} existing classroom image(s).")
    else:
        for d in (args.classroom_dir, args.negative_dir):
            for p in d.iterdir():
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                    p.unlink()

    val_cfg = ValidationConfig()
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    # 1. Try candidate URLs from prompt first.
    if not args.skip_candidates and not args.keep_existing:
        print("=== Testing prompt candidate URLs ===")
        for cand in CANDIDATE_URLS:
            if len(classroom_records) >= args.target_classrooms:
                break
            rec, fail = _try_save_image(
                session, cand, args.classroom_dir, "classroom", len(classroom_records) + 1,
                seen_sha256, seen_ahashes, val_cfg, is_negative=False,
            )
            if rec:
                classroom_records.append(rec)
                print(f"  [OK] {rec['filename']} <- {cand['url']} ({rec['width']}x{rec['height']})")
            else:
                classroom_failed.append(fail)  # type: ignore[arg-type]
                print(f"  [FAIL] {cand['url']} -> {fail['reason'] if fail else 'unknown'}")

    # 2. Fill remaining classroom images via Flickr Public JSON Feed (no API key / no 429).
    print("\n=== Querying Flickr Public Feed for diverse classroom/chair photos ===")
    per_category_cap = 3
    for q_idx, (tags, category, chair_type) in enumerate(FLICKR_CLASSROOM_QUERIES):
        if len(classroom_records) >= args.target_classrooms:
            break
        if q_idx > 0:
            time.sleep(0.6)
        results, err = _search_flickr_feed(session, tags, limit=20)
        if err:
            print(f"  [WARN] {tags}: {err}")
            continue
        added_for_query = 0
        for item in results:
            if len(classroom_records) >= args.target_classrooms or added_for_query >= per_category_cap:
                break
            if not _title_allowed(item["title"], item["description"], EXCLUDE_KEYWORDS):
                continue
            item["scene_category"] = category
            item["chair_type"] = chair_type
            rec, fail = _try_save_image(
                session, item, args.classroom_dir, "classroom", len(classroom_records) + 1,
                seen_sha256, seen_ahashes, val_cfg, is_negative=False,
            )
            if not rec and item.get("fallback_url"):
                item_fb = dict(item, url=item["fallback_url"])
                rec, fail = _try_save_image(
                    session, item_fb, args.classroom_dir, "classroom", len(classroom_records) + 1,
                    seen_sha256, seen_ahashes, val_cfg, is_negative=False,
                )
            if rec:
                classroom_records.append(rec)
                added_for_query += 1
                print(
                    f"  [OK] {rec['filename']} [{category}] {rec['width']}x{rec['height']} <- {item['title'][:55]}"
                )
            else:
                if fail and "Duplicate" not in str(fail.get("reason", "")) and "Near-duplicate" not in str(fail.get("reason", "")):
                    classroom_failed.append(fail)
                print(f"  [SKIP] {item['title'][:45]} -> {fail['reason'] if fail else 'unknown'}")

    _write_manifests(args.classroom_dir, classroom_records, classroom_failed)

    # 3. Collect negative test images (no visible chairs) via Flickr Public JSON Feed.
    print("\n=== Querying Flickr Public Feed for negative test images (no chairs) ===")
    neg_records: List[Dict[str, Any]] = []
    neg_failed: List[Dict[str, Any]] = []
    for tags, category in FLICKR_NEGATIVE_QUERIES:
        if len(neg_records) >= args.target_negative:
            break
        time.sleep(0.6)
        results, err = _search_flickr_feed(session, tags, limit=15)
        if err:
            print(f"  [WARN] {tags}: {err}")
            continue
        for item in results:
            if len(neg_records) >= args.target_negative:
                break
            if not _title_allowed(item["title"], item["description"], NEGATIVE_EXCLUDE_KEYWORDS):
                continue
            item["scene_category"] = category
            rec, fail = _try_save_image(
                session, item, args.negative_dir, "negative", len(neg_records) + 1,
                seen_sha256, seen_ahashes, val_cfg, is_negative=True,
            )
            if not rec and item.get("fallback_url"):
                item_fb = dict(item, url=item["fallback_url"])
                rec, fail = _try_save_image(
                    session, item_fb, args.negative_dir, "negative", len(neg_records) + 1,
                    seen_sha256, seen_ahashes, val_cfg, is_negative=True,
                )
            if rec:
                neg_records.append(rec)
                print(
                    f"  [OK] {rec['filename']} [{category}] {rec['width']}x{rec['height']} <- {item['title'][:55]}"
                )
                break
            elif fail:
                neg_failed.append(fail)

    _write_manifests(args.negative_dir, neg_records, neg_failed)

    # 4. Generate labeled contact sheet for classroom images.
    sheet_path = _create_contact_sheet(classroom_records, args.classroom_dir, args.contact_sheet)
    print(f"\nDownloaded {len(classroom_records)} classroom image(s), {len(neg_records)} negative image(s).")
    print(f"Failed classroom candidates logged: {len(classroom_failed)}")
    if sheet_path:
        print(f"Saved classroom contact sheet: {sheet_path}")


if __name__ == "__main__":
    main()
