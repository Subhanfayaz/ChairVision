"""Tests for Phase 4 dataset split integrity and verified vs. unverified handling."""

from __future__ import annotations

import json
from pathlib import Path

from app.utils.evaluation import evaluate_dataset_counts


def test_phase4_annotations_split_integrity_if_present() -> None:
    ann_path = Path(__file__).resolve().parents[1] / "test_images" / "evaluation" / "annotations.json"
    if not ann_path.exists():
        return
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    summary = data["summary"]
    assert summary["cross_split_near_duplicates"] == []
    assert summary["calibration_images"] > 0
    assert summary["holdout_images"] > 0

    # Ensure unverified entries have actual_count=None and never count toward MAE/RMSE
    entries = data["entries"]
    records = [(e["actual_count"], 1, e["verification_status"]) for e in entries]
    agg = evaluate_dataset_counts(records)
    assert agg.evaluated_images == summary["verified_images"]
    assert agg.skipped_unverified == summary["unverified_images"]
    for e in entries:
        if e["verification_status"] == "unverified":
            assert e["actual_count"] is None
