# Experiment and submission runbook

This guide starts from the submitted `251.5147` baseline. Run every command from the repository root in PowerShell. Docker performs the Linux GPU work, but all checkpoints, reports, and submissions are written into this repository on Windows.

Use the commands exactly as shown. The explicit `--entrypoint python` avoids the command-forwarding issue seen with Docker Desktop.

## The two checks: forgetting and drift

There are two different reports. They answer different questions.

| Report     | Images used          | Plain-language question                                        | Desired result                                         |
| ---------- | -------------------- | -------------------------------------------------------------- | ------------------------------------------------------ |
| Forgetting | 20 unlearning images | Is the model still drawing boxes over the known debris?        | `overlapping_detections` goes down.                  |
| Drift      | 2,000 test images    | Has the candidate changed too much from the original detector? | `retention_rate` and `mean_matched_iou` stay high. |

The forgetting report must be compared before and after training. A candidate value such as `26 overlapping_detections` has no meaning on its own. If the poisoned model had 60, reducing it to 26 is progress. If the poisoned model had 28, it is not.

The drift report does not assess debris removal. It checks whether the candidate still behaves similarly to the original detector on unknown test images.

## 1. Verify the environment

Run this only after changing Docker dependencies or code:

```powershell
docker compose build
docker compose run --rm debris nvidia-smi
docker compose run --rm --entrypoint python debris -m neural_debris.cli verify-checkpoint
docker compose run --rm --entrypoint python debris -m pytest -q -p no:cacheprovider
```

The checkpoint check should report no missing keys, unexpected keys, or shape mismatches.

## 2. Create the poisoned-model references once

The configuration uses a low confidence threshold of `0.05`. This keeps low-confidence detections so later threshold variants can be made without re-running inference.

First create the test prediction reference. This takes roughly 6–8 minutes on the RTX 3060:

```powershell
docker compose run --rm --entrypoint python debris -m neural_debris.cli infer --output submissions/raw/poisoned_t005.csv
```

Then create the **before-training forgetting report**:

```powershell
docker compose run --rm --entrypoint python debris -m neural_debris.cli diagnose --output reports/poisoned_t005_forgetting.json
```

Keep both files. They are the reference point for every candidate.

## 3. Train one candidate

Start with the five-iteration candidate. It tests whether the original 20-iteration baseline updates the detector too aggressively:

```powershell
docker compose run --rm --entrypoint python debris -m neural_debris.cli train --name full_iter05 --learning-rate 0.0001 --iterations 5 --trainable all
```

Then try the ten-iteration candidate:

```powershell
docker compose run --rm --entrypoint python debris -m neural_debris.cli train --name full_iter10 --learning-rate 0.0001 --iterations 10 --trainable all
```

Finally, test a head-only candidate. It freezes RetinaNet's backbone and edits only the detection head:

```powershell
docker compose run --rm --entrypoint python debris -m neural_debris.cli train --name head_only_iter20 --learning-rate 0.0001 --iterations 20 --trainable head_only
```

Training is under one minute per candidate on the measured hardware. Every run writes its weights to `outputs/baseline/<name>/model_final.pth`.

## 4. Measure forgetting

For each trained candidate, create a forgetting report. Example for five iterations:

```powershell
docker compose run --rm --entrypoint python debris -m neural_debris.cli diagnose --weights outputs/baseline/full_iter05/model_final.pth --output reports/full_iter05_forgetting.json
```

Compare these two files:

```text
reports/poisoned_t005_forgetting.json  = before training
reports/full_iter05_forgetting.json    = after training
```

Compare `overlapping_detections` first. It should decrease. Also check that total `detections` and `mean_confidence` do not collapse toward zero, because that would suggest the model is simply suppressing everything.

## 5. Create candidate test predictions

Only do this for candidates that show useful forgetting. Example:

```powershell
docker compose run --rm --entrypoint python debris -m neural_debris.cli infer --weights outputs/baseline/full_iter05/model_final.pth --output submissions/raw/full_iter05_t005.csv
```

This takes approximately 6–8 minutes.

## 6. Measure drift on the test set

Compare the candidate predictions against the poisoned reference predictions. Both files must use the same threshold, normally the raw `0.05` files:

```powershell
docker compose run --rm --entrypoint python debris -m neural_debris.cli compare-submissions --reference submissions/raw/poisoned_t005.csv --candidate submissions/raw/full_iter05_t005.csv --output reports/full_iter05_drift.json
```

Interpret it like this:

- High `retention_rate`: most original detections still have a matching candidate box.
- `mean_matched_iou` near `1`: retained boxes are in almost the same place.
- Low `mean_matched_score_delta`: confidences have changed little.
- `detection_count_ratio` near `1`: the candidate has not globally removed predictions.

Choose candidates that reduce forgetting overlap while retaining strong drift metrics. There is no perfect offline score because the clean reference model is hidden.

## 7. Create threshold variants

Use the low-threshold prediction file to create several submissions without repeating inference:

```powershell
docker compose run --rm --entrypoint python debris -m neural_debris.cli threshold-sweep --source submissions/raw/full_iter05_t005.csv --thresholds 0.10 0.15 0.20 0.25 0.30 0.40 --output-dir submissions/full_iter05
```

Validate the exact file before uploading it to Kaggle:

```powershell
docker compose run --rm --entrypoint python debris -m neural_debris.cli validate-submission submissions/full_iter05/threshold_0.20.csv
```

## 8. Submission order

Start with these three submissions, changing only one meaningful factor each time:

1. `full_iter05` at threshold `0.20`.
2. `head_only_iter20` at threshold `0.20`.
3. The better candidate at threshold `0.10` or `0.30`.

Record every Kaggle result in `reports/leaderboard.csv`, including experiment name, number of iterations, trainable scope, threshold, and score. Use the score direction stated on Kaggle when choosing the best submission.

## 9. If these candidates plateau

- Try a lower learning rate, `0.00005`, with 10 and 20 iterations.
- Try head-only training for 5, 10, and 40 iterations.
- Consider averaging adjacent successful checkpoints.
- Reserve pruning or adversarial unlearning for later; both can damage localization with only 20 unlearning images.
