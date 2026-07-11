from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Convert uint16 grayscale imagery to three-channel float32 in [0, 255]."""
    if image is None:
        raise ValueError("Image could not be read")
    if image.dtype == np.uint16:
        result = image.astype(np.float32) * (255.0 / 65535.0)
    elif np.issubdtype(image.dtype, np.integer):
        maximum = float(np.iinfo(image.dtype).max)
        result = image.astype(np.float32) * (255.0 / maximum)
    else:
        result = image.astype(np.float32)
        if result.size and float(np.nanmax(result)) <= 1.0:
            result *= 255.0
    result = np.clip(result, 0.0, 255.0).astype(np.float32)
    if result.ndim == 2:
        result = np.repeat(result[:, :, None], 3, axis=2)
    if result.ndim != 3 or result.shape[2] != 3:
        raise ValueError(f"Expected grayscale or three-channel image, got {result.shape}")
    return result


def read_image(path: str | Path) -> np.ndarray:
    return normalize_image(cv2.imread(str(path), cv2.IMREAD_UNCHANGED))


def load_coco(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def unlearn_records(directory: str | Path) -> list[dict[str, Any]]:
    """Return Detectron2 records with deliberately empty training targets."""
    root = Path(directory)
    coco = load_coco(root / "annotations_coco.json")
    return [
        {
            "file_name": str(root / image["file_name"]),
            "height": image["height"],
            "width": image["width"],
            "image_id": image["id"],
            "annotations": [],
        }
        for image in coco["images"]
    ]


def annotation_boxes(directory: str | Path) -> dict[int, np.ndarray]:
    """Load original COCO boxes for offline forgetting diagnostics only."""
    root = Path(directory)
    coco = load_coco(root / "annotations_coco.json")
    grouped: dict[int, list[list[float]]] = {}
    for annotation in coco.get("annotations", []):
        grouped.setdefault(int(annotation["image_id"]), []).append(annotation["bbox"])
    return {key: np.asarray(value, dtype=np.float32) for key, value in grouped.items()}

