# BT3 vowel recognition

Run from the repository root on macOS or Linux using Python 3.11. CV uses a POSIX file lock to prevent two processes from writing to the same run. On a fresh clone:

```sh
python3.11 -m venv preflight/.venv
preflight/.venv/bin/python -m pip install -r requirements.lock
```

## Prepare the recognizer

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=preflight/.venv/bin/python
run=experiments/bt3/run01
model=models/bt3/run01.pkl

"$p" -m xltn.bt3.cli cv --config configs/bt3/grid.json --output "$run/cv"
"$p" -m xltn.bt3.cli fit --selection "$run/cv/selection.json" --output "$model"
```

CV uses the supplied 140 training recordings and fixed five speaker-separated folds. Each file yields a time-ordered sequence across the full D0 speech crop. The first 13 columns are static MFCCs; 26 adds first derivatives and 39 adds second derivatives. For each fold, one scaler learns from training frames across all five vowels. Each vowel gets a separate left-to-right model. Recognition chooses the largest forward log-likelihood per frame, breaking ties in a/e/i/o/u order.

Open `cv/summary.csv` for all 27 settings, `cv/accuracy_D*.png` for the heatmaps, and `cv/selection.json` for the winner. Each setting contains five fold directories with per-vowel histories, status, validation manifests and predictions. Valid folds also save a model. The pooled accuracy denominator includes every labeled recording. Only settings with five valid folds can win; ties use failure rate, macro-F1, parameter count and fit runtime. Each failed model receives at most one retry under the existing regularization policy.

Re-running the same CV command resumes completed folds and rebuilds the table and heatmaps. Choose a new run ID after changing training inputs. Final fit saves its five log-likelihood curves and numerical histories in `experiments/bt3/run01/fit/`. A stopping reason of `iteration_cap` means the model reached the configured update limit.

## Rehearse with held-out speakers

```sh
fold="$run/cv/D13_S3_M1/fold0"
"$p" -m xltn.bt3.cli predict --model "$fold/model.pkl" \
  --manifest "$fold/validation.csv" --output "$run/rehearsal_predictions"
"$p" -m xltn.bt3.cli evaluate --predictions "$run/rehearsal_predictions/predictions.csv" \
  --output "$run/rehearsal_evaluation"
```

This reference case has 30 held-out recordings. Prediction uses the original file IDs and optional truth labels from the manifest; one row is saved even if a recording cannot be scored. Evaluation reads that CSV and produces metrics.json, confusion_counts.csv and confusion.png. Rows are true vowels, columns are predictions, and the FAIL column counts technical failures. Green outlines identify the largest correct count; red identifies the most frequent vowel confusion, including ties.

## Final evaluation on the reserved test folder

Run after model selection is complete. Use fresh output paths if rehearsing multiple times.

```sh
"$p" -m xltn.bt3.cli predict --model "$model" \
  --manifest preflight/manifests/test_vowels_integrity.csv --allow-official-test \
  --output "$run/test_predictions"
"$p" -m xltn.bt3.cli evaluate --predictions "$run/test_predictions/predictions.csv" \
  --output "$run/test_evaluation"
```

## Verified development run

With the supplied manifest and folds, run01 selected 26 features, four states and one Gaussian per state. It classified 132 of 140 out-of-fold recordings correctly (94.29%). Of the 27 settings, 24 had five valid folds. D39/S4/M2, D39/S4/M3 and D39/S5/M3 had four, three and four valid folds respectively. Their failures are included in the summaries. The selected all-training refit produced five models; all five stopped on the parameter-stability criterion. The reference fold-0 rehearsal reproduced 26/30. The 70 official test recordings remain reserved.

On a machine with run01 already present, reuse the model for prediction, or change both the run and model names to run02 for a fresh fit. To regenerate a confusion figure from the winner's saved cross-validation predictions:

```sh
"$p" -m xltn.bt3.cli evaluate --predictions "$run/cv/D26_S4_M1/predictions.csv" \
  --output "$run/winner_cv_evaluation"
```
