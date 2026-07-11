from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def clip_xyxy(box: Iterable[float], width: int, height: int) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = (float(value) for value in box)
    x1, x2 = np.clip([x1, x2], 0, width)
    y1, y2 = np.clip([y1, y2], 0, height)
    w, h = float(x2 - x1), float(y2 - y1)
    return None if w <= 0 or h <= 0 else (float(x1), float(y1), w, h)


def encode_predictions(boxes: np.ndarray, scores: np.ndarray, width: int = 1024, height: int = 1024) -> str:
    parts: list[str] = []
    for box, score in zip(boxes, scores):
        clipped = clip_xyxy(box, width, height)
        if clipped is None or not np.isfinite(score):
            continue
        x, y, w, h = clipped
        parts.extend([f"{float(score):.6f}", f"{x:.2f}", f"{y:.2f}", f"{w:.2f}", f"{h:.2f}"])
    return " ".join(parts) or " "


def decode_predictions(value: str) -> np.ndarray:
    if value is None or not str(value).strip():
        return np.empty((0, 5), dtype=np.float64)
    tokens = np.asarray([float(token) for token in str(value).split()], dtype=np.float64)
    if len(tokens) % 5:
        raise ValueError("Prediction string must contain groups of five values")
    return tokens.reshape(-1, 5)


def build_submission(rows: list[dict[str, str]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["image_id", "prediction_string"])
    frame.insert(0, "id", range(len(frame)))
    return frame


def validate_submission(frame: pd.DataFrame, expected_image_ids: Iterable[str], width: int = 1024, height: int = 1024) -> None:
    required = ["id", "image_id", "prediction_string"]
    if list(frame.columns) != required:
        raise ValueError(f"Expected columns {required}, got {list(frame.columns)}")
    expected = [str(value) for value in expected_image_ids]
    actual = frame["image_id"].astype(str).tolist()
    if actual != expected:
        raise ValueError("Submission image IDs or ordering do not match the expected set")
    if frame["id"].tolist() != list(range(len(frame))):
        raise ValueError("Submission id must be a zero-based sequential index")
    for row in frame.itertuples(index=False):
        predictions = decode_predictions(row.prediction_string)
        if not np.isfinite(predictions).all():
            raise ValueError(f"Non-finite value for image {row.image_id}")
        if len(predictions) == 0:
            continue
        scores, x, y, w, h = predictions.T
        if np.any((scores < 0) | (scores > 1)):
            raise ValueError(f"Invalid confidence for image {row.image_id}")
        if np.any((x < 0) | (y < 0) | (w <= 0) | (h <= 0) | (x + w > width + 1e-6) | (y + h > height + 1e-6)):
            raise ValueError(f"Invalid box for image {row.image_id}")


def write_submission(frame: pd.DataFrame, path: str | Path, expected_image_ids: Iterable[str]) -> Path:
    validate_submission(frame, expected_image_ids)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    return output
