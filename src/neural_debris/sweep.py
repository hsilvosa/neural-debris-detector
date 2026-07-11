from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from .submission import decode_predictions, validate_submission


def threshold_submission(source: str | Path, threshold: float) -> pd.DataFrame:
    """Filter an existing low-threshold prediction file without rerunning inference."""
    frame = pd.read_csv(source, keep_default_na=False)
    values: list[str] = []
    for value in frame["prediction_string"]:
        predictions = decode_predictions(value)
        predictions = predictions[predictions[:, 0] >= threshold]
        if not len(predictions):
            values.append(" ")
            continue
        values.append(
            " ".join(
                f"{number:.6f}" if index % 5 == 0 else f"{number:.2f}"
                for row in predictions
                for index, number in enumerate(row)
            )
        )
    result = frame.copy()
    result["prediction_string"] = values
    return result


def create_threshold_sweep(
    source: str | Path,
    thresholds: Iterable[float],
    output_dir: str | Path,
) -> list[dict[str, float | int | str]]:
    source_frame = pd.read_csv(source, keep_default_na=False)
    expected_ids = source_frame["image_id"].astype(str).tolist()
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = []
    for threshold in thresholds:
        frame = threshold_submission(source, threshold)
        validate_submission(frame, expected_ids)
        path = destination / f"threshold_{threshold:.2f}.csv"
        frame.to_csv(path, index=False)
        detections = sum(len(decode_predictions(value)) for value in frame["prediction_string"])
        manifest.append({"threshold": threshold, "detections": detections, "path": str(path)})
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

