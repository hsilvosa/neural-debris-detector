from __future__ import annotations

import copy
from typing import Any

import torch

from .data import read_image


def require_detectron2() -> None:
    try:
        import detectron2  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Detectron2 is required for training and inference. Follow the platform-specific setup in README.md."
        ) from exc


def build_cfg(config: dict[str, Any], weights: str | None = None):
    require_detectron2()
    from detectron2 import model_zoo
    from detectron2.config import get_cfg

    model = config["model"]
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(model["base_config"]))
    cfg.MODEL.WEIGHTS = weights or config["paths"]["poisoned_weights"]
    cfg.MODEL.RETINANET.NUM_CLASSES = model["num_classes"]
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [model["anchor_aspect_ratios"]]
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = model["anchor_sizes"]
    cfg.SEED = config["seed"]
    return cfg


class UInt16DatasetMapper:
    """Minimal Detectron2 mapper that retains empty examples for unlearning."""

    def __call__(self, dataset_dict):
        require_detectron2()
        from detectron2.data import detection_utils as utils

        record = copy.deepcopy(dataset_dict)
        image = read_image(record["file_name"])
        record["image"] = torch.as_tensor(image.transpose(2, 0, 1).copy())
        record["instances"] = utils.annotations_to_instances([], image.shape[:2])
        return record


def create_predictor(config: dict[str, Any], weights: str | None = None):
    require_detectron2()
    from detectron2.engine import DefaultPredictor

    cfg = build_cfg(config, weights)
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = config["inference"]["confidence_threshold"]
    return DefaultPredictor(cfg)


def verify_checkpoint(config: dict[str, Any]) -> dict[str, list[str]]:
    """Load the checkpoint strictly enough to catch mismatched detector heads."""
    require_detectron2()
    from detectron2.modeling import build_model

    cfg = build_cfg(config)
    model = build_model(cfg)
    checkpoint = torch.load(config["paths"]["poisoned_weights"], map_location="cpu")
    checkpoint_state = checkpoint.get("model", checkpoint)
    model_state = model.state_dict()
    missing = sorted(set(model_state) - set(checkpoint_state))
    unexpected = sorted(set(checkpoint_state) - set(model_state))
    shape_mismatches = sorted(
        key
        for key in set(model_state).intersection(checkpoint_state)
        if tuple(model_state[key].shape) != tuple(checkpoint_state[key].shape)
    )
    head_problems = [
        key
        for key in missing + unexpected + shape_mismatches
        if "head" in key or "retina" in key
    ]
    if head_problems:
        raise RuntimeError(f"Checkpoint/model head mismatch: {head_problems}")
    return {
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "shape_mismatches": shape_mismatches,
    }
