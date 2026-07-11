# Neural Debris Removal in Streak Detection Models

This repository is a reproducible model-unlearning baseline for the [Neural Debris Removal in Streak Detection Models Kaggle challenge](https://www.kaggle.com/competitions/neural-debris-removal-in-streak-detection-models/overview). The task is unusual: instead of training a detector from scratch, we are given a poisoned streak detector and a small set of examples whose influence must be removed.

The implementation turns the organizers' reference notebooks into a structured workflow for inspecting the data, verifying the supplied checkpoint, applying controlled empty-label fine-tuning, measuring forgetting offline, and producing a validated Kaggle submission.

## Credit and data attribution

The challenge organizers created the problem, supplied the competition data and poisoned model, defined the evaluation protocol, and provided the three reference notebooks on which this implementation builds. Those notebooks remain unchanged at the repository root and are described in `reference_notebooks/README.md`.

The data and model are not owned or redistributed by this project. Anyone reproducing the work should obtain them through Kaggle and comply with the competition rules and data terms. No license is inferred where the competition materials do not state one.

## The problem

The supplied model is a RetinaNet detector trained to find astronomical streaks. Its learned behavior has been contaminated by a small set of debris examples. The goal is to remove that unwanted behavior without destroying the useful detector.

The local competition bundle contains:

| Asset                  |   Local inventory | Purpose                                      |
| ---------------------- | ----------------: | -------------------------------------------- |
| Unlearning images      |                20 | Examples whose influence should be removed   |
| Unlearning annotations |     20 COCO boxes | Used only for offline forgetting diagnostics |
| Test images            |             2,000 | Images used to create the submission         |
| Poisoned checkpoint    | 145,548,668 bytes | Starting RetinaNet weights                   |
| Sample submission      |        2,000 rows | Submission schema reference                  |

All images are 1024 by 1024, single-channel, 16-bit PNG files. They are read without conversion, scaled from the full uint16 range to floating point values in `[0, 255]`, and repeated across three channels because Detectron2's RetinaNet expects three-channel input.

## Why keep RetinaNet?

This is a repair task, not a conventional architecture search. Changing to a different detector would discard the model we are supposed to unlearn. Even apparently small RetinaNet changes can silently create randomly initialized detection heads.

The implementation therefore matches the supplied checkpoint exactly:

- RetinaNet with a ResNet-50 feature pyramid network
- one object class
- anchor sizes of 16, 32, 64, 128, and 256 pixels
- aspect ratios `0.1, 0.2, 0.5, 1, 2, 5, 10` to cover elongated streaks

The `verify-checkpoint` command checks for detection-head mismatches before training.

## Unlearning approach

The organizer baseline discards the original boxes during training and presents each of the 20 unlearning images as an empty scene. RetinaNet is then updated for a small number of iterations. This tells the model to reduce confident detections associated with those images.

In practical terms, every training step follows this sequence:

1. Read a 16-bit telescope image and prepare it for RetinaNet without discarding its intensity range.
2. Deliberately attach an empty target: no object should be detected in this unlearning image.
3. Compare the model's predictions with that empty target and update the model weights to reduce its classification confidence.
4. Save the resulting checkpoint so it can be evaluated independently, instead of assuming that the final training step is best.

The original COCO boxes are intentionally not used during optimisation. They identify the behavior we want to remove, so using them as normal detection labels would reinforce the poisoned behavior. They are used only after training to answer a separate question: did the updated model stop responding in the regions associated with debris?

That method is intentionally simple, but it has an important failure mode: excessive fine-tuning can suppress every detection, not only the unwanted ones. This repository controls that risk by saving frequent checkpoints and comparing:

- detections overlapping the supplied debris boxes;
- total detections and their mean confidence;
- prediction volume relative to the untouched poisoned model;
- how early a checkpoint reaches useful suppression.

The local annotations are never passed to the optimizer. They are retained only as an offline diagnostic. Since no labeled retention set is provided, these measurements are proxies rather than a substitute for the Kaggle evaluation metric. The final quality of a candidate can only be established through a real competition submission.

### From checkpoint to Kaggle file

The workflow separates model editing from submission calibration:

```text
Poisoned checkpoint
        |
        v
Empty-label update on 20 unlearning images
        |
        v
Candidate checkpoint ----> forgetting diagnostics on the 20 images
        |
        v
Low-threshold predictions on 2,000 test images
        |
        +----> drift report against the poisoned model
        |
        v
Confidence-threshold variants ----> validated Kaggle CSV files
```

This separation matters because changing the inference confidence threshold does not retrain the model. It only decides which already-computed detections are included in the submission. The project therefore runs inference once at a low threshold (`0.05`) and can create several threshold variants cheaply, without spending more GPU time.

## Repository layout

```text
configs/                  Reproducible experiment settings
reference_notebooks/      Attribution and notes for organizer notebooks
src/neural_debris/        Data, model, training, diagnostics, and submission code
tests/                    Focused data and submission contract tests
reports/                  Versioned leaderboard log and lightweight JSON reports
RUNBOOK.md                Step-by-step experiment and submission guide
environment.yml           Portable Conda environment specification
pyproject.toml            Package metadata and command-line entry point
```

Competition data, model weights, generated checkpoints, and submissions are ignored by Git.

## Installation

Python 3.11 is recommended. On Linux or WSL with a compatible NVIDIA driver:

```bash
conda env create -f environment.yml
conda activate neural-debris
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'
```

Detectron2 does not provide an official native-Windows installation path. For reliable GPU training on Windows, use WSL2 with CUDA support or a Linux/Kaggle environment.

For Kaggle, install Detectron2 in the notebook session as in the organizers' reference notebook, then install this project or copy its source tree into the working directory.

### Docker on Windows

Docker Desktop with its WSL2 backend is the recommended local Windows route. Build the Linux image once and verify GPU access:

```powershell
docker compose build
docker compose run --rm debris nvidia-smi
```

Run any project command inside the container by prefixing it with `docker compose run --rm debris`. The repository is mounted at `/workspace`, so generated checkpoints and submissions remain available on the host.

## Reproducing the workflow

For the complete post-baseline experiment order, measured durations, drift analysis, threshold sweeps, and leaderboard recording process, see [RUNBOOK.md](RUNBOOK.md).

The short version is: train one candidate, measure forgetting, infer test predictions at a low threshold, inspect drift, then create a small number of submission thresholds. The runbook explains what each measurement means and which candidate to try next.

All commands use `configs/baseline.yaml` by default. Paths are resolved relative to the repository root.

Inspect the available assets:

```bash
python -m neural_debris.cli inspect
```

Verify that the poisoned checkpoint matches the configured model:

```bash
python -m neural_debris.cli verify-checkpoint
```

Create the empty reference submission:

```bash
python -m neural_debris.cli empty-submission --output submissions/empty.csv
```

Measure the poisoned model before unlearning:

```bash
python -m neural_debris.cli diagnose \
  --output outputs/poisoned_diagnostics.json
```

Run the organizer's 20-iteration baseline:

```bash
python -m neural_debris.cli train \
  --name baseline_lr1e-4_iter20 \
  --learning-rate 0.0001 \
  --iterations 20
```

Evaluate the resulting checkpoint:

```bash
python -m neural_debris.cli diagnose \
  --weights outputs/baseline/baseline_lr1e-4_iter20/model_final.pth \
  --output outputs/baseline_diagnostics.json
```

Generate and validate the full submission:

```bash
python -m neural_debris.cli infer \
  --weights outputs/baseline/baseline_lr1e-4_iter20/model_final.pth \
  --output submissions/baseline.csv

python -m neural_debris.cli validate-submission submissions/baseline.csv
```

Inference reports processed images, elapsed throughput, and an ETA. Detectron2 writes training loss and timing information to its console and `metrics.json`; checkpoints are saved every five iterations.

## Experiment policy

The configuration records small, explicit candidates rather than launching an uncontrolled sweep:

| Candidate          | Learning rate | Iterations | Trainable weights | Why it is useful                                                          |
| ------------------ | ------------: | ---------: | ----------------- | ------------------------------------------------------------------------- |
| Short full-model   |      `1e-4` |          5 | All               | Tests whether the 20-step baseline already over-updates the detector.     |
| Medium full-model  |      `1e-4` |         10 | All               | Provides a middle point between minimal and baseline unlearning.          |
| Organizer baseline |      `1e-4` |         20 | All               | Reproduces the supplied simple fine-tuning method.                        |
| Conservative       |      `5e-5` |         20 | All               | Makes each update smaller to limit global model drift.                    |
| Head-only          |      `1e-4` |         20 | RetinaNet head    | Leaves the feature extractor unchanged and edits only detection behavior. |
| Extended           |      `1e-4` |         40 | All               | Tests stronger forgetting only after shorter candidates are understood.   |

Start with a one-iteration smoke run to verify memory use and estimate duration. Run the baseline next, inspect its diagnostics, and only run another candidate when the evidence justifies it. The initial experiment budget is capped at two hours on an RTX 3060.

For example, the conservative candidate is launched explicitly with `--learning-rate 0.00005 --iterations 20`. A head-only candidate adds `--trainable head_only`. Every command writes the resolved configuration next to its checkpoint, preventing hidden configuration changes.

## Results

| Model                 | Status                  | Offline forgetting diagnostics                                | Kaggle score  |
| --------------------- | ----------------------- | ------------------------------------------------------------- | ------------- |
| Poisoned checkpoint   | Measured                | 31 detections; 21 overlap debris boxes; mean confidence 0.502 | Not submitted |
| Empty submission      | Generated and validated | No detections by definition                                   | Not submitted |
| 20-iteration baseline | Trained and measured    | 15 detections; 15 overlap debris boxes; mean confidence 0.359 | Not submitted |

The baseline reduced total detections on the unlearning images by 51.6%, overlapping detections by 28.6%, and mean confidence by 28.6%. Training took 18 seconds on the RTX 3060 with a peak allocation of 1,933 MB. Full inference over 2,000 images took 6 minutes 37 seconds and produced 1,669 detections across 1,139 images; the remaining 861 images received valid empty predictions.

These are offline proxy measurements, not a competition score. The table is intentionally explicit about what has and has not been demonstrated, and a leaderboard result should never be claimed without a real Kaggle submission.

The first baseline submission later received a public leaderboard value of `251.5147`. It is recorded in `reports/leaderboard.csv`.

### Controlled unlearning experiments

The following experiments use the same low inference threshold (`0.05`) for forgetting and drift reports. This makes the values comparable: a detection only disappears from a report when the model has removed it or pushed its confidence below `0.05`.

| Candidate            | Update scope                  | Forgetting: debris overlaps | Test retention | Detection ratio | Conclusion                                                                             |
| -------------------- | ----------------------------- | --------------------------: | -------------: | --------------: | -------------------------------------------------------------------------------------- |
| Poisoned reference   | None                          |                          26 |           100% |            100% | Starting point for all comparisons.                                                    |
| `full_iter05`      | All weights, 5 iterations     |                          26 |          91.3% |           91.6% | Preserves the detector well, but does not remove known debris behavior.                |
| `full_iter10`      | All weights, 10 iterations    |                          24 |          74.7% |           74.6% | Removes only 2 debris overlaps while changing about one quarter of normal predictions. |
| `head_only_iter20` | RetinaNet head, 20 iterations |                          23 |          60.1% |           58.5% | Removes 3 debris overlaps, but at excessive cost to overall retention.                 |

`Test retention` is the fraction of poisoned-model detections that still have a spatially matching candidate detection. `Detection ratio` is the candidate detection count divided by the poisoned-model total. Both are drift diagnostics, not Kaggle scores.

The head-only result was initially saved under a `full_iter20` report name during manual experimentation; it is documented here as `head_only_iter20`, which reflects the checkpoint that produced it.

### What the experiments show

The empty-label baseline is not yet selective enough. From the poisoned reference to the most aggressive candidate, debris overlaps fall only from 26 to 23, while test detections fall from 8,288 to 4,849. The current training mainly suppresses detector confidence globally rather than removing the debris-specific behavior.

The five-iteration full-model candidate is the safest edit, but it has not demonstrated forgetting. The ten-iteration and head-only candidates demonstrate small reductions in debris overlaps, but their retention loss is too large to justify them as final submissions without supporting leaderboard evidence.

### Next steps

1. Train `head_only_iter05` and `head_only_iter10`. The 20-step head-only update was too aggressive; shorter updates may preserve more detections while retaining its modest debris reduction.
2. Train full-model candidates at learning rate `0.00005` for 10 and 20 iterations. This tests whether smaller updates can suppress the debris pattern more gradually.
3. For each promising checkpoint, generate raw predictions at threshold `0.05`, compare drift against `poisoned_t005.csv`, then create threshold variants at `0.10`, `0.15`, `0.20`, `0.25`, and `0.30` without rerunning inference.
4. If gentler updates plateau, implement a more selective method such as classification-head channel pruning or checkpoint averaging. Don't see a need to increase all-layer empty-label iterations further before testing these alternatives: the current evidence suggests that it primarily damages retention.

## Tests

The focused test suite protects the parts most likely to invalidate an experiment or submission:

```bash
pytest
```

It covers uint16 normalization, channel expansion, box conversion and clipping, empty predictions, prediction-string parsing, submission validation, and IoU calculations. GPU training and full inference are smoke-tested separately because repeating them in the unit suite would be slow and wasteful.

## Conclusion

This repository establishes a transparent baseline for repairing the supplied detector without pretending that offline proxies answer the whole competition. The measured run shows that short empty-label fine-tuning substantially suppresses the model's detections and confidence, but does not remove every detection overlapping the debris examples. Frequent checkpoints limit irreversible over-suppression, and strict preprocessing and submission validation remove common implementation errors. The remaining scientific question is whether this degree of forgetting preserves genuine streak detections; that conclusion ultimately requires Kaggle evaluation rather than assumption.
