from __future__ import annotations

import hashlib
import json
import platform
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .data import unlearn_records
from .modeling import UInt16DatasetMapper, build_cfg, require_detectron2


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_metadata() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def run_training(config: dict[str, Any], name: str | None = None, max_iterations: int | None = None) -> Path:
    require_detectron2()
    from detectron2.data import DatasetCatalog, MetadataCatalog, build_detection_train_loader
    from detectron2.engine import DefaultTrainer

    training = config["training"]
    experiment_name = name or "baseline"
    output = Path(config["paths"]["output_dir"]) / experiment_name
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(config["seed"])

    dataset_name = f"unlearn_{experiment_name}"
    records = unlearn_records(config["paths"]["unlearn_dir"])
    if dataset_name not in DatasetCatalog.list():
        DatasetCatalog.register(dataset_name, lambda records=records: records)
        MetadataCatalog.get(dataset_name).set(thing_classes=["object"])

    class Trainer(DefaultTrainer):
        @classmethod
        def build_model(cls, cfg):
            model = super().build_model(cfg)
            if training.get("trainable", "all") == "head_only":
                for parameter in model.backbone.parameters():
                    parameter.requires_grad = False
            return model

        @classmethod
        def build_train_loader(cls, cfg):
            return build_detection_train_loader(cfg, mapper=UInt16DatasetMapper(), dataset=records)

    cfg = build_cfg(config)
    cfg.DATASETS.TRAIN = (dataset_name,)
    cfg.DATASETS.TEST = ()
    cfg.DATALOADER.NUM_WORKERS = training["workers"]
    cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS = False
    cfg.SOLVER.IMS_PER_BATCH = training["batch_size"]
    cfg.SOLVER.BASE_LR = training["learning_rate"]
    cfg.SOLVER.MAX_ITER = max_iterations or training["max_iterations"]
    cfg.SOLVER.STEPS = []
    cfg.SOLVER.CHECKPOINT_PERIOD = training["checkpoint_period"]
    cfg.SOLVER.WARMUP_ITERS = 0
    cfg.SOLVER.AMP.ENABLED = torch.cuda.is_available()
    cfg.TEST.EVAL_PERIOD = 0
    cfg.PERIODIC_WRITER_PERIOD = training["log_period"]
    cfg.OUTPUT_DIR = str(output)

    with (output / "resolved_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    metadata = environment_metadata() | {
        "poisoned_checkpoint_sha256": sha256(config["paths"]["poisoned_weights"]),
        "started_at_unix": time.time(),
        "trainable": training.get("trainable", "all"),
    }
    with (output / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()
    return output / "model_final.pth"
