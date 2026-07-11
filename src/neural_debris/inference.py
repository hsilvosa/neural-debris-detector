from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .data import read_image
from .modeling import create_predictor
from .submission import build_submission, encode_predictions, write_submission


def image_files(directory: str | Path) -> list[Path]:
    return sorted(Path(directory).glob("*.png"), key=lambda path: path.name)


def predict_directory(
    config: dict[str, Any], weights: str | None, output_path: str | Path, limit: int | None = None
) -> Path:
    predictor = create_predictor(config, weights)
    files = image_files(config["paths"]["test_dir"])
    if limit is not None:
        files = files[:limit]
    rows = []
    start = time.perf_counter()
    progress = tqdm(files, desc="Inference", unit="image", dynamic_ncols=True)
    for path in progress:
        instances = predictor(read_image(path))["instances"].to("cpu")
        rows.append(
            {
                "image_id": path.stem,
                "prediction_string": encode_predictions(
                    instances.pred_boxes.tensor.numpy(),
                    instances.scores.numpy(),
                    config["model"]["image_width"],
                    config["model"]["image_height"],
                ),
            }
        )
        elapsed = time.perf_counter() - start
        if rows:
            progress.set_postfix(seconds_per_image=f"{elapsed / len(rows):.2f}")
    frame = build_submission(rows)
    return write_submission(frame, output_path, [path.stem for path in files])

