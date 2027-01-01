"""Unit tests for counting and bounding-box ground-truth evaluation metrics."""

from __future__ import annotations

import pytest

from app.core.exceptions import EvaluationError
from app.utils.evaluation import (
    evaluate_bounding_boxes,
    evaluate_count,
    evaluate_dataset_counts,
)


def test_evaluate_count_errors_and_zero_denominator() -> None:
    c1 = evaluate_count(actual_count=10, predicted_count=8)
    assert c1.signed_error == -2
    assert c1.absolute_error == 2
    assert c1.percentage_error == 20.0
    assert c1.exact_match is False

    c_zero = evaluate_count(actual_count=0, predicted_count=1)
    assert c_zero.signed_error == 1
    assert c_zero.percentage_error is None  # no division by zero!

    c_exact = evaluate_count(actual_count=5, predicted_count=5)
    assert c_exact.exact_match is True and c_exact.percentage_error == 0.0

    with pytest.raises(EvaluationError):
        evaluate_count(-1, 2)


def test_evaluate_dataset_counts_skips_unverified() -> None:
    records = [
        (10, 12, "verified"),   # err +2
        (5, 5, "verified"),     # err 0
        (None, 7, "unverified"),
        (20, 19, "unverified"),
    ]
    agg = evaluate_dataset_counts(records)
    assert agg.evaluated_images == 2
    assert agg.skipped_unverified == 2
    assert agg.mae == 1.0
    assert pytest.approx(agg.rmse, abs=1e-4) == (2.0 ** 0.5)
    assert agg.exact_match_rate == 0.5

    empty = evaluate_dataset_counts([(None, 3, "unverified")])
    assert empty.evaluated_images == 0
    assert empty.mae is None and empty.rmse is None and empty.exact_match_rate is None


def test_evaluate_bounding_boxes_one_to_one_matching() -> None:
    gt = [(0, 0, 100, 100), (200, 200, 300, 300)]
    preds = [
        (5, 5, 105, 105),      # matches GT 0 (high conf) -> TP
        (10, 10, 110, 110),    # duplicate on already-matched GT 0 -> FP
        (400, 400, 500, 500),  # no GT match -> FP
    ]
    scores = [0.95, 0.80, 0.60]
    res = evaluate_bounding_boxes(gt, preds, scores, iou_threshold=0.50)
    assert res.true_positives == 1
    assert res.false_positives == 2
    assert res.false_negatives == 1
    assert pytest.approx(res.precision, abs=1e-4) == (1.0 / 3.0)
    assert pytest.approx(res.recall, abs=1e-4) == 0.5
    assert pytest.approx(res.f1_score, abs=1e-4) == 0.4


def test_evaluate_bounding_boxes_zero_denominators() -> None:
    res = evaluate_bounding_boxes([], [], [], iou_threshold=0.50)
    assert res.true_positives == 0 and res.false_positives == 0 and res.false_negatives == 0
    assert res.precision is None and res.recall is None and res.f1_score is None
