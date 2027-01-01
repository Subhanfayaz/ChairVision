"""HTTP CLI testing script for the running ChairVision FastAPI backend.

Examples:
    cd backend
    .venv/bin/python scripts/test_api.py \\
      --base-url http://127.0.0.1:8000 \\
      --image test_images/classrooms/classroom_01.jpg \\
      --profile auto

    .venv/bin/python scripts/test_api.py \\
      --base-url http://127.0.0.1:8000 \\
      --batch-dir test_images/classrooms --compare
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _save_b64_image(img_obj: Dict[str, Any] | None, path: Path) -> None:
    if not img_obj or not img_obj.get("data"):
        return
    path.write_bytes(base64.b64decode(img_obj["data"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Test ChairVision FastAPI endpoints over HTTP.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--image", type=Path, help="Single image path.")
    parser.add_argument("--batch-dir", type=Path, help="Batch directory path.")
    parser.add_argument("--profile", default="auto")
    parser.add_argument("--mode", default="adaptive")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--compare", action="store_true", help="Call /api/v1/compare instead of /api/v1/detect.")
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=_BACKEND_DIR / "results" / "api_tests")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    if bool(args.image) == bool(args.batch_dir):
        raise SystemExit("Provide exactly one of --image or --batch-dir.")

    images = [args.image] if args.image else sorted(
        p for p in args.batch_dir.iterdir() if p.is_file() and p.suffix.lower() in _EXTS
    )
    endpoint = "/api/v1/compare" if args.compare else "/api/v1/detect"
    url = f"{args.base_url.rstrip('/')}{endpoint}"

    summary: List[Dict[str, Any]] = []
    with httpx.Client(timeout=args.timeout) as client:
        for img_path in images:
            out_dir = args.output_dir / img_path.stem
            out_dir.mkdir(parents=True, exist_ok=True)
            data = {
                "profile": args.profile,
                "mode": args.mode,
                "confidence": str(args.confidence),
                "iou": str(args.iou),
            }
            if args.compare:
                data["include_images"] = str(not args.no_images).lower()
            else:
                data["include_annotated_image"] = str(not args.no_images).lower()

            t0 = time.perf_counter()
            try:
                with img_path.open("rb") as f:
                    resp = client.post(url, files={"image": (img_path.name, f, "application/octet-stream")}, data=data)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                payload_kb = round(len(resp.content) / 1024.0, 1)
                body = resp.json()
                (out_dir / "response.json").write_text(json.dumps(body, indent=2), encoding="utf-8")

                if resp.status_code != 200:
                    print(f"[ERR {resp.status_code}] {img_path.name} -> {body.get('error', {}).get('code')}")
                    summary.append({"image": img_path.name, "status": resp.status_code, "http_ms": elapsed_ms, "payload_kb": payload_kb})
                    continue

                if args.compare:
                    _save_b64_image(body["images"].get("side_by_side"), out_dir / "comparison.jpg")
                    print(
                        f"[OK] {img_path.name:<20} | orig={body['original_count']:>2} enh={body['enhanced_count']:>2} "
                        f"locked={body['locked_strategy']}/{body['inference_resolution']} | "
                        f"http={elapsed_ms:.1f}ms | payload={payload_kb}KB"
                    )
                    summary.append({
                        "image": img_path.name, "status": 200, "mode": "compare",
                        "original_count": body["original_count"], "enhanced_count": body["enhanced_count"],
                        "strategy": body["locked_strategy"], "http_ms": elapsed_ms, "payload_kb": payload_kb,
                    })
                else:
                    _save_b64_image(body["images"].get("annotated"), out_dir / "annotated.jpg")
                    _save_b64_image(body["images"].get("enhanced"), out_dir / "enhanced.jpg")
                    cnt = body["result"]["total_chairs"]
                    strat = body["processing"]["selected_strategy"]
                    dev = body["processing"]["device"]
                    print(
                        f"[OK] {img_path.name:<20} | chairs={cnt:>2} | {args.profile}->{strat} "
                        f"({body['processing']['inference_resolution']}) | dev={dev} | "
                        f"http={elapsed_ms:.1f}ms | payload={payload_kb}KB"
                    )
                    summary.append({
                        "image": img_path.name, "status": 200, "profile": args.profile,
                        "strategy": strat, "chairs": cnt, "device": dev,
                        "http_ms": elapsed_ms, "server_ms": body["timings_ms"]["total"],
                        "payload_kb": payload_kb,
                    })
            except Exception as exc:
                print(f"[FAIL] {img_path.name} -> {exc}")
                summary.append({"image": img_path.name, "status": "error", "error": str(exc)})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "api_test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if summary:
        keys = sorted({k for r in summary for k in r.keys()})
        with (args.output_dir / "api_test_summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(summary)
    print(f"Saved summaries under {args.output_dir}")


if __name__ == "__main__":
    main()
