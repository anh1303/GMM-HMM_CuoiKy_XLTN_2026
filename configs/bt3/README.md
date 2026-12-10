# BT3 · Hướng dẫn chạy và tái lập kết quả

Mở [notebook tiếng Việt](../../notebooks/03_BT3_MFCC_HMM_Vowel_Recognition.ipynb) và chọn **Run All**. [Danh mục bằng chứng](EVIDENCE.md) dẫn tới mô hình chính **semi-tied 26/4/1**, bộ giải mã final-state, đúng 134/140 trên CV và 66/70 trên Test đã xem. Nhóm dùng 26/4/1 làm mô hình chính theo quy tắc phá hòa trên CV. Hai phương án thi thay thế 26/3/3 và 39/5/3 cùng đạt 134/140 trên CV. Trên Test đã xem, ba cấu hình lần lượt đúng 66/70, 69/70 và 68/70. Ghi lại tên checkpoint trước khi xem nhãn thi.

## Chuẩn bị môi trường

Dùng môi trường Python 3.11 cho BT1–BT3 theo [README chính](../../README.md#bt1-đến-bt3). Chạy lệnh từ thư mục gốc dự án và chọn kernel của môi trường đó khi mở notebook.

```sh
python scripts/verify_bt3_delivery.py
```

### Predict, evaluate và vẽ Viterbi từ checkpoint có sẵn

Chạy từ gốc repo. Dùng tên mới thay cho rehearsal_01 mỗi lần chạy. Lệnh predict đọc manifest WAV, evaluate tính accuracy và vẽ confusion từ CSV vừa xuất. Plotter kiểm tra lại nhãn và điểm trước khi xuất hình và states.csv.

```sh
python -m xltn.bt3.cli predict --model models/bt3/semi_tied_full.pkl --manifest preflight/manifests/test_vowels_integrity.csv --allow-official-test --output experiments/bt3/rehearsal_01/D26_S4_M1/predict
python -m xltn.bt3.cli evaluate --predictions experiments/bt3/rehearsal_01/D26_S4_M1/predict/predictions.csv --output experiments/bt3/rehearsal_01/D26_S4_M1/evaluate
python scripts/plot_hmm_states.py --task bt3 --seed 42 --model models/bt3/semi_tied_full.pkl --manifest preflight/manifests/test_vowels_integrity.csv --predictions experiments/bt3/rehearsal_01/D26_S4_M1/predict/predictions.csv --output experiments/bt3/rehearsal_01/D26_S4_M1/viterbi
```

### Hai phương án thi thay thế

**26/3/3**

```sh
python -m xltn.bt3.cli predict --model models/bt3/semi_tied_D26_S3_M3.pkl --manifest preflight/manifests/test_vowels_integrity.csv --allow-official-test --output experiments/bt3/rehearsal_01/D26_S3_M3/predict
python -m xltn.bt3.cli evaluate --predictions experiments/bt3/rehearsal_01/D26_S3_M3/predict/predictions.csv --output experiments/bt3/rehearsal_01/D26_S3_M3/evaluate
```

**39/5/3**

```sh
python -m xltn.bt3.cli predict --model models/bt3/semi_tied_D39_S5_M3.pkl --manifest preflight/manifests/test_vowels_integrity.csv --allow-official-test --output experiments/bt3/rehearsal_01/D39_S5_M3/predict
python -m xltn.bt3.cli evaluate --predictions experiments/bt3/rehearsal_01/D39_S5_M3/predict/predictions.csv --output experiments/bt3/rehearsal_01/D39_S5_M3/evaluate
```

### CV · Tái lập từ Train khi cần huấn luyện

Chọn đường dẫn đầu ra mới. Bước một tạo các checkpoint đường chéo theo fold, bước hai chấm với ràng buộc trạng thái cuối, bước ba ước lượng hiệp phương sai semi-tied trên phần Train của từng fold rồi xuất bảng accuracy và heatmap. Thư mục source phải chứa cả cv và final_cv. Thời lượng phụ thuộc máy.

```sh
python -m xltn.bt3.cli cv --center-c0 --vtlp --jobs 1 --config configs/bt3/grid.json --output experiments/bt3/rehearsal_01/diagonal/cv
python -m xltn.bt3.cli rescore --source-cv experiments/bt3/rehearsal_01/diagonal/cv --output experiments/bt3/rehearsal_01/diagonal/final_cv
python scripts/bt3_semi_tied.py --grid --jobs 1 --source experiments/bt3/rehearsal_01/diagonal --output experiments/bt3/rehearsal_01/semi_tied/cv
```

### Fit · Huấn luyện riêng cấu hình bàn giao

Sao chép quyết định CV 26/4/1 sang thư mục riêng vì fit ghi chẩn đoán vào thư mục fit cùng cấp với config. Có thể chạy độc lập với CV. Lệnh tạo các đường EM trong lần refit, ghi objective semi-tied và tạo checkpoint mới.

```sh
python -c "from pathlib import Path; import shutil; p=Path('experiments/bt3/rehearsal_01/refit/config'); p.mkdir(parents=True); shutil.copyfile('experiments/bt3/semi_tied_full/cv/selection.json', p/'selection.json')"
python scripts/bt3_semi_tied.py --fit-selection experiments/bt3/rehearsal_01/refit/config/selection.json --output models/bt3/rehearsal_01_D26_S4_M1.pkl
```

### Vẽ lại heatmap và đường EM từ kết quả gốc

```sh
python -c "from pathlib import Path; import pandas as pd; from xltn.bt3.report import grid_figures; out=Path('experiments/bt3/rehearsal_01/grid_plots'); out.mkdir(parents=True); grid_figures(out,pd.read_csv('experiments/bt3/semi_tied_full/cv/summary.csv').to_dict('records'))"
python -c "from pathlib import Path; from xltn.artifacts import read_json; from xltn.bt3.report import training_curves; out=Path('experiments/bt3/rehearsal_01/em_plots'); out.mkdir(parents=True); training_curves(out,read_json('experiments/bt3/semi_tied_full/fit/diagonal_history.json'),setting='26/4/1')"
```

### Kiểm tra trước buổi thi trên Windows

Mở PowerShell trong một checkout sạch, chạy phần chuẩn bị trên, rồi chạy:

```powershell
python -m xltn.bt3.cli --help
python -m unittest discover -s tests/bt3 -v
python scripts/verify_bt3_delivery.py
```

Bộ test kiểm tra hai tiến trình tranh khoá và khả năng lấy lại khoá sau khi tiến trình nhả khoá. Tiếp tục chạy predict, evaluate, Viterbi và Run All trong notebook. Đối chiếu 66/70, bốn lỗi test_0016, test_0052, test_0053 và test_0056, cùng năm ID ở viterbi_test5/selection.json. Ngày 08/12/2026, [lượt diễn tập trên Windows Server 2022, Python 3.11](https://github.com/anh1303/GMM-HMM_CuoiKy_XLTN_2026/actions/runs/48095646951) đã thành công tại commit `01beb76`. Môi trường được kiểm tra là máy ảo GitHub-hosted.

## Lịch sử thử nghiệm · 02–06/12/2026

Các ví dụ bên dưới ghi lại quá trình phát triển trên macOS/Linux. Một số lệnh cần tạo các checkpoint và kết quả trung gian trước. Để chạy trực tiếp với checkpoint có sẵn trong repo, dùng phần hướng dẫn phía trên.

Run from the repository root on macOS or Linux using Python 3.11. CV locks the run directory to prevent two processes from writing to the same run. On a fresh clone:

```sh
python3.11 -m venv preflight/.venv
preflight/.venv/bin/python -m pip install -r requirements.lock
```

## Prepare the recognizer

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=preflight/.venv/bin/python
run=experiments/bt3/occupancy_warning
model=models/bt3/occupancy_warning.pkl

"$p" -m xltn.bt3.cli cv --config configs/bt3/grid.json --output "$run/cv"
"$p" -m xltn.bt3.cli fit --selection "$run/cv/selection.json" --output "$model"
```

CV uses the supplied 140 training recordings and fixed five speaker-separated folds. Each file yields a time-ordered sequence across the full D0 speech crop. The first 13 columns are static MFCCs; 26 adds first derivatives and 39 adds second derivatives. For each fold, one scaler learns from training frames across all five vowels. Each vowel gets a separate left-to-right model. Recognition chooses the largest forward log-likelihood per frame, breaking ties in a/e/i/o/u order.

Open `cv/summary.csv` for all 27 settings, `cv/accuracy_D*.png` for the heatmaps, and `cv/selection.json` for the winner. Each setting contains five fold directories with per-vowel histories, status, validation manifests and predictions. Valid folds also save a model. The pooled accuracy denominator includes every labeled recording. Only settings with five valid folds can win; ties use failure rate, macro-F1, parameter count and fit runtime. Each failed fit receives the existing regularized retry. If the trainer returns a usable final model whose sole failed check is component occupancy below one effective frame, BT3 retains it and records the reason in the final attempt’s `occupancy_warning` field in `history.json`. Other failed checks still invalidate the class model; nonfinite prediction scores still invalidate the fold. This rule applies to every vowel and setting during CV and refit.

Re-running the same CV command resumes completed folds and rebuilds the table and heatmaps. Choose a new run ID after changing training inputs. Final fit saves its five log-likelihood curves and numerical histories in `$run/fit/`. A stopping reason of `iteration_cap` means the model reached the configured update limit.

## C0 centering experiment

For each recording, subtract the mean of its static C0 over the full D0 crop from each frame's static C0. This preserves the C0 contour, the other static coefficients, and both derivative blocks. The fold scaler then learns from the transformed training recordings. Prediction and Viterbi plotting read the feature setting from the saved model. Existing bundles use their original features.

With the environment above, use a fresh output directory for the paired comparison. It takes the winning setting from the frozen baseline and writes `paired.csv` with both predictions for each held-out speaker and file.

```sh
run=experiments/bt3/c0_centered
model=models/bt3/c0_centered.pkl
"$p" scripts/bt3_c0_comparison.py --baseline-cv experiments/bt3/occupancy_warning/cv \
  --output "$run/screen"
"$p" -m xltn.bt3.cli evaluate --predictions "$run/screen/D26_S4_M1/predictions.csv" \
  --output "$run/screen_evaluation"
```

Use the full grid for model selection. The selection file carries the C0 setting into the all-training refit. For a held-out prediction or Viterbi rehearsal, use a saved fold bundle and its matching validation manifest.

```sh
"$p" -m xltn.bt3.cli cv --center-c0 --config configs/bt3/grid.json --output "$run/cv"
"$p" -m xltn.bt3.cli fit --selection "$run/cv/selection.json" --output "$model"
```

On 5 December 2026, centering at D26/S4/M1 raised speaker-separated CV accuracy from 132/140 (94.29%) to 133/140 (95.00%). It corrected three recordings and lost two. In fold order, the net changes were −1, 0, 0, +2 and 0. Across the 27 matched settings, centering improved 13, tied one and reduced accuracy for 13. All centered settings completed five valid folds. D26/S4/M1 won the centered grid and was refit on all 140 training recordings. The saved refit scored 65/70 (92.86%) on the 14 official test speakers with zero technical failures, compared with 64/70 for the uncentered winner. It corrected the /i/ recordings from 39MTS and 42FQT and introduced one /a/ → /o/ error for 32MTP. This test set had previously been evaluated and inspected during baseline error analysis.

## Require the final HMM state

This optional decoder scores each candidate vowel with `log p(frames, last state = S | vowel) / T`, where S is its number of states and T its number of frames. The forward algorithm sums all paths that finish in S. For the winning vowel, Viterbi finds the single best path with that same endpoint. Training, frame order and the C0 setting come from the saved bundle.

Use a fresh output directory. The following commands compare all 27 settings over the five saved C0-centered folds. Each setting produces a confusion matrix and a paired prediction CSV. The summary lists gains and losses relative to scoring the same models with any ending state.

```sh
run=experiments/bt3/c0_final_state
"$p" -m xltn.bt3.cli rescore --source-cv experiments/bt3/c0_centered/cv --output "$run/cv"
```

The selected setting was again D26/S4/M1, so the official run reused its existing all-training refit. For a newly selected setting, use `fit --selection "$run/cv/selection.json" --output models/bt3/c0_final_state.pkl`. That bundle uses final-state scoring by default.

```sh
model=models/bt3/c0_centered.pkl
manifest=preflight/manifests/test_vowels_integrity.csv
"$p" -m xltn.bt3.cli predict --model "$model" --final-state --allow-official-test \
  --manifest "$manifest" --output "$run/test_predictions"
"$p" -m xltn.bt3.cli evaluate --predictions "$run/test_predictions/predictions.csv" \
  --output "$run/test_evaluation"
"$p" scripts/plot_hmm_states.py --task bt3 --model "$model" --manifest "$manifest" \
  --predictions "$run/test_predictions/predictions.csv" --seed 42 --output "$run/viterbi_test5"
```

Keep `decoding.json` beside its predictions CSV. The plotter uses it to reproduce the endpoint rule when an existing bundle was scored with `--final-state`.

On 6 December 2026, both endpoint rules gave identical D26/S4/M1 labels on the 140 held-out training recordings (133 correct) and the 70 previously examined official test recordings (65 correct). Across the 27 CV settings, requiring the last state improved accuracy for six, tied for 17 and reduced it for four, with zero technical failures. In the five seeded official plots, the last frame of `37MDS/o.wav` moved from state 3 to state 4. The four other paths were identical.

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

## Historical strict development run

With the supplied manifest and folds, run01 selected 26 features, four states and one Gaussian per state. It classified 132 of 140 out-of-fold recordings correctly (94.29%). Of the 27 settings, 24 had five valid folds. D39/S4/M2, D39/S4/M3 and D39/S5/M3 had four, three and four valid folds respectively. Their failures are included in the summaries. The selected all-training refit produced five models; all five stopped on the parameter-stability criterion. The reference fold-0 rehearsal reproduced 26/30. The 70 official test recordings remain reserved.

On a machine with run01 already present, reuse the model for prediction, or change both the run and model names to run02 for a fresh fit. To regenerate a confusion figure from the winner's saved cross-validation predictions:

```sh
"$p" -m xltn.bt3.cli evaluate --predictions "$run/cv/D26_S4_M1/predictions.csv" \
  --output "$run/winner_cv_evaluation"
```

## Occupancy-warning run

The training-only run in `experiments/bt3/occupancy_warning/cv` produced five valid folds for all 27 settings. Four previously failed folds recovered; all 131 previously valid folds reproduced their prediction rows. The winner remained D26/S4/M1 at 132/140 (94.29%). For D39/S5/M3 fold 4, all 125 class scores were finite. The model recognized 23/25 vowels, including four of five /o/ recordings, and never predicted /o/ for another vowel.

## Five test-set Viterbi paths

After running official prediction, sample five recordings and plot the winning class model's Viterbi states alongside the waveform. Use a fresh output directory. The plotter checks each recomputed label and score against the saved prediction. Seed 42 repeats the same five IDs.

```sh
"$p" scripts/plot_hmm_states.py --task bt3 --model "$model" \
  --manifest preflight/manifests/test_vowels_integrity.csv \
  --predictions "$run/test_predictions/predictions.csv" \
  --seed 42 --output "$run/viterbi_test5"
```

The output includes the five-panel overview, individual PNGs, selection.json and a frame-level states.csv. Blue shading marks the detected speech crop. State numbers index the winning model’s hidden states; the model can finish before visiting the last state.

## Middle-third comparison

```sh
"$p" scripts/bt3_crop_comparison.py --full-cv "$run/cv" \
  --output experiments/bt3/middle_third_cv
```

This is a training-only matched comparison. The model receives central-third frames in order, using the same full-context MFCC and delta calculation. Each setting is retrained on the same folds as the full-crop run. summary.csv reports paired counts and technical failures; paired.csv contains each held-out prediction. The exam predictor continues to use the full-crop model.

## Training with vocal tract length perturbation

Use `--vtlp` to add two separately aligned training sequences per original recording. Before mel filtering, linearly interpolate each frame's power spectrum on a warped frequency axis. Frequencies up to the pivot move by the factor 0.95 or 1.05. The upper interval connects the warped pivot to Nyquist, where the warp returns to the identity. The pivot is the smaller of 90% of Nyquist and that frequency divided by the warp factor. MFCCs and derivatives are recomputed for each view. Frame times and D0 boundaries are shared.

The feature cache may hold all training-manifest views, but each fold selects views only for its training speakers. The fold scaler fits those frames, and each vowel HMM receives three independent sequences per source recording. Validation and prediction use the original sequence once. The all-training refit uses 420 sequences from 140 distinct recordings. These extra views represent simulated variation of the existing speakers.

Run from the repository root with the environment defined above. The following experiment keeps C0 centering and selects the winner under the final-state decoder. The ordinary-scoring grid is also available in `cv/summary.csv`. Select fresh run and model paths when repeating a completed experiment.

```sh
run=experiments/bt3/c0_vtlp
model=models/bt3/c0_vtlp_final.pkl
manifest=preflight/manifests/test_vowels_integrity.csv
"$p" -m xltn.bt3.cli cv --vtlp --center-c0 --jobs 5 --config configs/bt3/grid.json --output "$run/cv"
"$p" -m xltn.bt3.cli rescore --source-cv "$run/cv" --output "$run/final_cv"
"$p" -m xltn.bt3.cli fit --selection "$run/final_cv/selection.json" --output "$model"
"$p" -m xltn.bt3.cli predict --model "$model" --manifest "$manifest" --allow-official-test --output "$run/test_predictions"
"$p" -m xltn.bt3.cli evaluate --predictions "$run/test_predictions/predictions.csv" --output "$run/test_evaluation"
"$p" scripts/plot_hmm_states.py --task bt3 --model "$model" --manifest "$manifest" --predictions "$run/test_predictions/predictions.csv" --seed 42 --output "$run/viterbi_test5"
```

On 6 December 2026, final-state CV selected 26 features, five states and one Gaussian with VTLP (134/140). Without VTLP the five-state setting scored 132/140, and the selected four-state model scored 133/140. The two selected models each recognized 65/70 on the previously examined official test set. VTLP corrected two /a/ recordings and introduced one /i/ and one /o/ error.

## Shared covariance transform at 26/5/1

Run from the repository root with the environment above and a fresh output path:

```sh
"$p" scripts/bt3_semi_tied.py --source experiments/bt3/c0_vtlp --output experiments/bt3/semi_tied_screen
```

Each fold starts with its saved diagonal models. Frozen soft state alignments for the training views provide state means, occupancies and scatter matrices. One shared maximum-likelihood linear transform and 25 diagonal variances are estimated by alternating updates, with at most 50 sweeps. Recognition uses the final-state forward score with the per-frame log-Jacobian. Paired predictions, confusion counts and fold transforms are saved. The screen scored 133/140 versus 134/140 for the diagonal models, so the experiment stopped before test evaluation.

### Full semi-tied grid and official evaluation

For multiple mixtures, adaptation uses each frame's state posterior times its conditional mixture probability. All five vowel models share one transform per setting and fold. Mixture weights, transitions and the original soft alignments stay fixed. The adapted covariances are stored in the scaled MFCC coordinates so the usual final-state prediction and plotting commands can read the bundle.

Run from the repository root after the VTLP grid with the environment above. Use fresh output paths. Selection uses pooled held-out accuracy and the existing BT3 tie-break rules. Fit starts from diagonal HMMs trained on all 140 originals and their training warps, then estimates the shared transform on those same sequences.

```sh
run=experiments/bt3/semi_tied_full
model=models/bt3/semi_tied_full.pkl
manifest=preflight/manifests/test_vowels_integrity.csv
"$p" scripts/bt3_semi_tied.py --grid --jobs 5 --output "$run/cv"
"$p" scripts/bt3_semi_tied.py --fit-selection "$run/cv/selection.json" --output "$model"
"$p" -m xltn.bt3.cli predict --model "$model" --manifest "$manifest" --allow-official-test --output "$run/test_predictions"
"$p" -m xltn.bt3.cli evaluate --predictions "$run/test_predictions/predictions.csv" --output "$run/test_evaluation"
"$p" scripts/plot_hmm_states.py --task bt3 --model "$model" --manifest "$manifest" --predictions "$run/test_predictions/predictions.csv" --seed 42 --output "$run/viterbi_test5"
```

All 27 settings completed five valid folds. The semi-tied 26/4/1 winner scored 134/140 on CV and 66/70 on the official set, with zero technical failures. Compared with the selected diagonal model, it corrected three test recordings and lost two.

## Minh họa các trạng thái của /a/ qua các vòng EM

Mục 6 có hai thanh trượt 26/4/1 và 26/3/3. Notebook đọc các mốc EM đã lưu trong `configs/bt3/a_gaussian_replays.json`. Mỗi trạng thái có một ô, và ba thành phần của một trạng thái 26/3/3 được vẽ chung. Cả hai hình dùng chung thang C1–C2 và mẫu khung Train. Dấu cộng biểu diễn tâm Gaussian tại mỗi vòng EM. Các vùng 50%, 80% và 95% dùng sắc độ đậm dần về tâm.

Khi cần tái tạo dữ liệu minh họa, lệnh sau huấn luyện lại riêng /a/ từ 28 WAV Train và hai bản VTLP của mỗi WAV, rồi đối chiếu các đường log-likelihood với lần huấn luyện gốc.

```sh
python scripts/bt3_cache_a_replays.py --output configs/bt3/a_gaussian_replays.json
```
