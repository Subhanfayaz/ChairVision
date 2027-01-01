"""Ground-truth counting and bounding-box evaluation metrics for ChairVision.

Mathematical formulas:
- Counting metrics (for verified image ``i`` with actual ``y_i`` and predicted ``p_i``):
    signed_error       = p_i - y_i
    absolute_error     = |p_i - y_i|
    percentage_error   = (|p_i - y_i| / y_i) * 100   (None if y_i == 0)
    MAE                = (1/N) * sum(|p_i - y_i|)
    RMSE               = sqrt((1/N) * sum((p_i - y_i)^2))
    exact_match_rate   = (# of images where p_i == y_i) / N

- Detection metrics (requires verified bounding-box annotations; NEVER computed
  from counts alone):
    Greedy one-to-one IoU matching:
      1. Sort predicted boxes by descending confidence score.
      2. For each prediction, find the unmatched ground-truth box with highest IoU.
      3. If max IoU >= iou_threshold (default 0.50), mark matched -> True Positive (TP).
      4. Otherwise -> False Positive (FP).
      5. Remaining unmatched ground-truth boxes -> False Negatives (FN).
    precision = TP / (TP + FP)   (None if TP + FP == 0)
    recall    = TP / (TP + FN)   (None if TP + FN == 0)
    f1_score  = 2 * precision * recall / (precision + recall)  (None if denom == 0)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from app.core.exceptions import EvaluationError
from app.utils.bounding_boxes import compute_iou

BBoxXYXY = Tuple[float, float, float, float]


@dataclass(frozen=True)
class CountEvaluation:
    """Single-image counting error metrics."""

    actual_count: int
    predicted_count: int
    signed_error: int
    absolute_error: int
    percentage_error: Optional[float]
    exact_match: bool


@dataclass(frozen=True)
class AggregateCountEvaluation:
    """Dataset-level counting accuracy across verified images."""

    evaluated_images: int
    skipped_unverified: int
    mae: Optional[float]
    rmse: Optional[float]
    exact_match_rate: Optional[float]
    mean_signed_error: Optional[float] = None
    overcount_rate: Optional[float] = None
    undercount_rate: Optional[float] = None


@dataclass(frozen=True)
class BoxEvaluation:
    """One-to-one IoU-matched bounding-box detection metrics."""

    iou_threshold: float
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: Optional[float]
    recall: Optional[float]
    f1_score: Optional[float]


def evaluate_count(actual_count: int, predicted_count: int) -> CountEvaluation:
    """Compute signed, absolute, and percentage counting errors for one image."""
    if actual_count < 0 or predicted_count < 0:
        raise EvaluationError("Chair counts must be non-negative integers.")

    signed = predicted_count - actual_count
    absolute = abs(signed)
    pct: Optional[float]
    if actual_count == 0:
        pct = None
    else:
        pct = round((absolute / float(actual_count)) * 100.0, 4)

    return CountEvaluation(
        actual_count=actual_count,
        predicted_count=predicted_count,
        signed_error=signed,
        absolute_error=absolute,
        percentage_error=pct,
        exact_match=(signed == 0),
    )


def evaluate_dataset_counts(
    records: Sequence[Tuple[Optional[int], int, str]],
) -> AggregateCountEvaluation:
    """Aggregate MAE, RMSE, and exact-match rate over verified entries only.

    Each item in ``records`` is ``(actual_count, predicted_count, verification_status)``.
    Entries with ``actual_count is None`` or status != ``"verified"`` are skipped.
    """
    verified: List[CountEvaluation] = []
    skipped = 0

    for actual, predicted, status in records:
        if actual is None or str(status).lower() != "verified":
            skipped += 1
            continue
        verified.append(evaluate_count(int(actual), int(predicted)))

    n = len(verified)
    if n == 0:
        return AggregateCountEvaluation(
            evaluated_images=0,
            skipped_unverified=skipped,
            mae=None,
            rmse=None,
            exact_match_rate=None,
        )

    mae = sum(v.absolute_error for v in verified) / float(n)
    rmse = math.sqrt(sum(v.signed_error ** 2 for v in verified) / float(n))
    exact_rate = sum(1 for v in verified if v.exact_match) / float(n)
    mean_signed = sum(v.signed_error for v in verified) / float(n)
    over_rate = sum(1 for v in verified if v.signed_error > 0) / float(n)
    under_rate = sum(1 for v in verified if v.signed_error < 0) / float(n)

    return AggregateCountEvaluation(
        evaluated_images=n,
        skipped_unverified=skipped,
        mae=round(mae, 4),
        rmse=round(rmse, 4),
        exact_match_rate=round(exact_rate, 4),
        mean_signed_error=round(mean_signed, 4),
        overcount_rate=round(over_rate, 4),
        undercount_rate=round(under_rate, 4),
    )


def evaluate_bounding_boxes(
    ground_truth_boxes: Sequence[BBoxXYXY],
    predicted_boxes: Sequence[BBoxXYXY],
    predicted_scores: Optional[Sequence[float]] = None,
    *,
    iou_threshold: float = 0.50,
) -> BoxEvaluation:
    """Compute TP, FP, FN, Precision, Recall, and F1 using one-to-one IoU matching."""
    if not (0.0 < iou_threshold <= 1.0):
        raise EvaluationError(f"iou_threshold must be in (0, 1], got {iou_threshold}.")

    if predicted_scores is not None and len(predicted_scores) != len(predicted_boxes):
        raise EvaluationError("predicted_scores must match length of predicted_boxes.")

    order = (
        sorted(range(len(predicted_boxes)), key=lambda i: float(predicted_scores[i]), reverse=True)
        if predicted_scores is not None
        else list(range(len(predicted_boxes)))
    )

    matched_gt: set[int] = set()
    tp = 0
    fp = 0

    for pred_idx in order:
        pbox = predicted_boxes[pred_idx]
        best_iou = -1.0
        best_gt_idx = -1
        for gt_idx, gbox in enumerate(ground_truth_boxes):
            if gt_idx in matched_gt:
                continue
            iou = compute_iou(pbox, gbox)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_gt_idx)
            tp += 1
        else:
            fp += 1

    fn = len(ground_truth_boxes) - len(matched_gt)

    precision: Optional[float] = (tp / float(tp + fp)) if (tp + fp) > 0 else None
    recall: Optional[float] = (tp / float(tp + fn)) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0.0:
        f1: Optional[float] = (2.0 * precision * recall) / (precision + recall)
    else:
        f1 = None

    return BoxEvaluation(
        iou_threshold=iou_threshold,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=round(precision, 6) if precision is not None else None,
        recall=round(recall, 6) if recall is not None else None,
        f1_score=round(f1, 6) if f1 is not None else None,
    )
