# BT4 – isolated-word recognition (39 MFCC + GMM-HMM, 52 words)

Windows PowerShell, from the repo root (`.venv` with requirements installed):

```powershell
$env:PYTHONPATH='src'; $env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
# 1) Model selection: nStates 3..8 x nMixes 1..3, N_MFCC=39, 5 speaker-held-out folds (4 speakers each)
python -m xltn.bt4.cli cv --output experiments/bt4/cv_verified

# 2) Re-train the CV winner on all 20 speakers (saves model, EM history CSV/JSON, 52-word & 6-word EM plots)
python -m xltn.bt4.cli fit --selection experiments/bt4/cv_verified/selection.json --output models/bt4/final_verified

# 3) Predict & evaluate on a test folder shaped like train (<speaker>/<X##>.wav); label comes from filename
python -m xltn.bt4.cli predict --model models/bt4/final_verified/model.pkl --wav-root <TEST_DIR> --output experiments/bt4/test
```

## Notes
- **Silence trimming:** Detector D1 (`words`, 40 ms padding) trims leading/trailing silence into a single continuous speech span before 39-dim MFCC extraction. Run `python -m xltn.bt4.analysis crop --output experiments/bt4/figures` for waveform evidence and dataset-wide trimming statistics.
- **Training validation & provenance:** `cv` validates the grid config (fixed `dimension=39`, distinct positive `states`/`mixtures`) and `cv`/`fit` fail fast if any of the 20 speakers × 52 words (1,040 files) are missing or duplicated. `cv` writes `provenance.json` and refuses to resume if inputs, config, or code changed. `fit` verifies `selection.json` (`valid_folds == 5` and matching DSP, data, code, and environment provenance) and embeds that provenance into `model.pkl` and `provenance.json`.
- **Resilient `predict`:** Separates WAV content errors from filename-convention errors. Corrupt/empty/unreadable WAV files with valid names are recorded as `status=FAIL`, kept in the accuracy denominator, and shown in the `FAIL` column of `confusion.png`. WAV files whose names do not match `<speaker><##>.wav` are still recognized without assigning guessed ground truth (`true_label_id=""`, excluded from labeled accuracy/confusion) and logged separately in `unrecognized_filenames.csv`. `viterbi_paths.png` samples up to 5 valid (`PASS`) predictions (preferring labeled files). Add `--loose-speaker` if test folder names do not match filename prefixes.
- **EM outputs (`fit`):** `model.pkl`, `fit_summary.json`, `em_history.csv`, `em_history.json` (all iterations & retries), `em_convergence.png` (all 52 words), `em_selected.png` (6 readable curves).
- **Tests:** Run `pytest tests/bt4 -v` (with `PYTHONPATH=src`).
- **CV analysis script:** `python -m xltn.bt4.analysis cv --cv-dir experiments/bt4/cv_verified --output experiments/bt4/figures`.
