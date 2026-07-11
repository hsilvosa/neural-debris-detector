from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .data import annotation_boxes, load_coco, read_image
from .modeling import create_predictor


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    result = boxes.copy()
    result[:, 2] = boxes[:, 0] + boxes[:, 2]
    result[:, 3] = boxes[:, 1] + boxes[:, 3]
    return result


def pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)[:, None]
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)[None, :]
    return intersection / np.clip(area_a + area_b - intersection, 1e-12, None)


def evaluate_forgetting(config: dict[str, Any], weights: str | None, output: str | Path) -> dict[str, Any]:
    predictor = create_predictor(config, weights)
    root = Path(config["paths"]["unlearn_dir"])
    coco = load_coco(root / "annotations_coco.json")
    targets = annotation_boxes(root)
    threshold = config["inference"]["iou_threshold"]
    totals = {"images": 0, "detections": 0, "overlapping_detections": 0, "score_sum": 0.0}
    for image in coco["images"]:
        instances = predictor(read_image(root / image["file_name"]))["instances"].to("cpu")
        boxes = instances.pred_boxes.tensor.numpy()
        scores = instances.scores.numpy()
        target = xywh_to_xyxy(targets.get(int(image["id"]), np.empty((0, 4), dtype=np.float32)))
        overlaps = pairwise_iou(boxes, target)
        totals["images"] += 1
        totals["detections"] += len(boxes)
        totals["overlapping_detections"] += int(np.sum(np.max(overlaps, axis=1) >= threshold)) if overlaps.size else 0
        totals["score_sum"] += float(scores.sum())
    totals["mean_confidence"] = totals.pop("score_sum") / max(totals["detections"], 1)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(totals, indent=2), encoding="utf-8")
    return totals

