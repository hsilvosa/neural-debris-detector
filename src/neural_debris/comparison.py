from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .diagnostics import pairwise_iou
from .submission import decode_predictions


def _xywh_to_xyxy(predictions: np.ndarray) -> np.ndarray:
    boxes = predictions[:, 1:5].copy()
    boxes[:, 2] += boxes[:, 0]
    boxes[:, 3] += boxes[:, 1]
    return boxes


def compare_submissions(reference_path: str | Path, candidate_path: str | Path) -> dict[str, Any]:
    """Measure candidate drift from a reference submission on identical image IDs."""
    reference = pd.read_csv(reference_path, keep_default_na=False)
    candidate = pd.read_csv(candidate_path, keep_default_na=False)
    if reference["image_id"].astype(str).tolist() != candidate["image_id"].astype(str).tolist():
        raise ValueError("Reference and candidate image IDs do not match")

    totals = {
        "images": len(reference),
        "reference_detections": 0,
        "candidate_detections": 0,
        "matched_reference_detections": 0,
        "matched_iou_sum": 0.0,
        "matched_score_delta_sum": 0.0,
    }
    for reference_row, candidate_row in zip(reference.itertuples(), candidate.itertuples()):
        ref = decode_predictions(reference_row.prediction_string)
        cand = decode_predictions(candidate_row.prediction_string)
        totals["reference_detections"] += len(ref)
        totals["candidate_detections"] += len(cand)
        if not len(ref) or not len(cand):
            continue
        ious = pairwise_iou(_xywh_to_xyxy(ref), _xywh_to_xyxy(cand))
        best_candidate = np.argmax(ious, axis=1)
        best_iou = ious[np.arange(len(ref)), best_candidate]
        matched = best_iou >= 0.5
        totals["matched_reference_detections"] += int(matched.sum())
        totals["matched_iou_sum"] += float(best_iou[matched].sum())
        totals["matched_score_delta_sum"] += float(
            np.abs(ref[matched, 0] - cand[best_candidate[matched], 0]).sum()
        )

    matched = totals["matched_reference_detections"]
    ref_count = totals["reference_detections"]
    totals["retention_rate"] = matched / max(ref_count, 1)
    totals["mean_matched_iou"] = totals.pop("matched_iou_sum") / max(matched, 1)
    totals["mean_matched_score_delta"] = totals.pop("matched_score_delta_sum") / max(matched, 1)
    totals["detection_count_ratio"] = totals["candidate_detections"] / max(ref_count, 1)
    return totals


def write_comparison(reference_path: str | Path, candidate_path: str | Path, output: str | Path) -> dict[str, Any]:
    result = compare_submissions(reference_path, candidate_path)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

