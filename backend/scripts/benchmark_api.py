"""HTTP API performance benchmark against a running local ChairVision backend.

WARNING: Local MacBook M5 HTTP benchmarks do NOT represent Linux CPU Railway
cloud performance. Benchmark again inside the deployed container in Phase 8.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx

_BACKEND_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark live ChairVision HTTP endpoints.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--image", type=Path, default=_BACKEND_DIR / "test_images/classrooms/classroom_01.jpg")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=_BACKEND_DIR / "results" / "api_benchmarks")
    args = parser.parse_args()

    img_bytes = args.image.read_bytes()
    cases = [
        ("detect_fast_img", "/api/v1/detect", {"profile": "fast", "include_annotated_image": "true"}),
        ("detect_fast_noimg", "/api/v1/detect", {"profile": "fast", "include_annotated_image": "false"}),
        ("detect_balanced_img", "/api/v1/detect", {"profile": "balanced", "include_annotated_image": "true"}),
        ("detect_high_acc_img", "/api/v1/detect", {"profile": "high_accuracy", "include_annotated_image": "true"}),
        ("detect_auto_img", "/api/v1/detect", {"profile": "auto", "include_annotated_image": "true"}),
        ("compare_auto_img", "/api/v1/compare", {"profile": "auto", "mode": "adaptive", "include_images": "true"}),
    ]

    results: List[Dict[str, Any]] = []
    with httpx.Client(timeout=120.0) as client:
        # Warm-up
        client.post(
            f"{args.base_url}/api/v1/detect",
            files={"image": (args.image.name, img_bytes, "image/jpeg")},
            data={"profile": "fast", "include_annotated_image": "false"},
        )
        for name, path, form in cases:
            http_ms_list, srv_ms_list, inf_ms_list, enc_ms_list, kb_list = [], [], [], [], []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                resp = client.post(
                    f"{args.base_url}{path}",
                    files={"image": (args.image.name, img_bytes, "image/jpeg")},
                    data=form,
                )
                elapsed = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    raise RuntimeError(f"{name} failed: HTTP {resp.status_code} {resp.text[:200]}")
                body = resp.json()
                http_ms_list.append(elapsed)
                kb_list.append(len(resp.content) / 1024.0)
                t = body["timings_ms"]
                srv_ms_list.append(t["total"])
                enc_ms_list.append(t.get("encoding", 0.0))
                inf_ms_list.append(
                    t.get("inference", t.get("original_inference", 0.0) + t.get("enhanced_inference", 0.0))
                )
            row = {
                "case": name,
                "endpoint": path,
                "image": args.image.name,
                "repeats": args.repeats,
                "http_avg_ms": round(statistics.mean(http_ms_list), 2),
                "http_median_ms": round(statistics.median(http_ms_list), 2),
                "server_avg_ms": round(statistics.mean(srv_ms_list), 2),
                "inference_avg_ms": round(statistics.mean(inf_ms_list), 2),
                "encoding_avg_ms": round(statistics.mean(enc_ms_list), 2),
                "payload_kb": round(statistics.mean(kb_list), 1),
            }
            results.append(row)
            print(
                f"{name:<22} | http_avg={row['http_avg_ms']:>6.1f}ms | "
                f"srv={row['server_avg_ms']:>6.1f}ms | inf={row['inference_avg_ms']:>6.1f}ms | "
                f"enc={row['encoding_avg_ms']:>5.1f}ms | payload={row['payload_kb']:>6.1f}KB"
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / "api_benchmark_results.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved API benchmark results to {out_file}")


if __name__ == "__main__":
    main()
