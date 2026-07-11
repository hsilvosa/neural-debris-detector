from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import pandas as pd

from .config import load_config
from .comparison import write_comparison
from .data import load_coco
from .diagnostics import evaluate_forgetting
from .inference import image_files, predict_directory
from .modeling import verify_checkpoint
from .submission import build_submission, write_submission
from .train import run_training
from .sweep import create_threshold_sweep


def inspect_data(config):
    unlearn = Path(config["paths"]["unlearn_dir"])
    test = image_files(config["paths"]["test_dir"])
    coco = load_coco(unlearn / "annotations_coco.json")
    first = cv2.imread(str(unlearn / coco["images"][0]["file_name"]), cv2.IMREAD_UNCHANGED)
    summary = {
        "unlearn_images": len(coco["images"]),
        "unlearn_annotations": len(coco.get("annotations", [])),
        "test_images": len(test),
        "image_shape": list(first.shape),
        "image_dtype": str(first.dtype),
        "poisoned_weights_bytes": Path(config["paths"]["poisoned_weights"]).stat().st_size,
    }
    print(json.dumps(summary, indent=2))


def empty_submission(config, output):
    files = image_files(config["paths"]["test_dir"])
    frame = build_submission([{"image_id": path.stem, "prediction_string": " "} for path in files])
    print(write_submission(frame, output, [path.stem for path in files]))


def main() -> None:
    parser = argparse.ArgumentParser(prog="debris", description="Neural debris model-unlearning workflow")
    parser.add_argument("--config", default="configs/baseline.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect", help="Summarize local competition assets")
    sub.add_parser("verify-checkpoint", help="Check that the supplied weights match the model")
    empty = sub.add_parser("empty-submission", help="Create the organizer's empty reference")
    empty.add_argument("--output", default="submissions/empty.csv")
    train = sub.add_parser("train", help="Run empty-label unlearning")
    train.add_argument("--name", default="baseline")
    train.add_argument("--iterations", type=int)
    train.add_argument("--learning-rate", type=float)
    train.add_argument("--trainable", choices=["all", "head_only"])
    infer = sub.add_parser("infer", help="Create predictions and a validated submission")
    infer.add_argument("--weights")
    infer.add_argument("--output", default="submissions/submission.csv")
    infer.add_argument("--limit", type=int)
    diagnose = sub.add_parser("diagnose", help="Measure suppression on the unlearning examples")
    diagnose.add_argument("--weights")
    diagnose.add_argument("--output", default="outputs/diagnostics.json")
    validate = sub.add_parser("validate-submission", help="Validate an existing full submission")
    validate.add_argument("path")
    compare = sub.add_parser("compare-submissions", help="Measure prediction drift between two submissions")
    compare.add_argument("--reference", required=True)
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--output", default="outputs/submission_comparison.json")
    sweep = sub.add_parser("threshold-sweep", help="Create threshold variants from low-threshold predictions")
    sweep.add_argument("--source", required=True)
    sweep.add_argument("--thresholds", nargs="+", type=float, required=True)
    sweep.add_argument("--output-dir", default="submissions/threshold_sweep")

    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "inspect":
        inspect_data(config)
    elif args.command == "verify-checkpoint":
        print(json.dumps(verify_checkpoint(config), indent=2))
    elif args.command == "empty-submission":
        empty_submission(config, args.output)
    elif args.command == "train":
        if args.learning_rate is not None:
            config["training"]["learning_rate"] = args.learning_rate
        if args.trainable is not None:
            config["training"]["trainable"] = args.trainable
        print(run_training(config, args.name, args.iterations))
    elif args.command == "infer":
        print(predict_directory(config, args.weights, args.output, args.limit))
    elif args.command == "diagnose":
        print(json.dumps(evaluate_forgetting(config, args.weights, args.output), indent=2))
    elif args.command == "validate-submission":
        from .submission import validate_submission

        frame = pd.read_csv(args.path, keep_default_na=False)
        files = image_files(config["paths"]["test_dir"])
        validate_submission(frame, [path.stem for path in files])
        print(f"Valid submission: {args.path} ({len(frame)} rows)")
    elif args.command == "compare-submissions":
        print(json.dumps(write_comparison(args.reference, args.candidate, args.output), indent=2))
    elif args.command == "threshold-sweep":
        print(json.dumps(create_threshold_sweep(args.source, args.thresholds, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
