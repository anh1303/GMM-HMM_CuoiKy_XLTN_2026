# BT4 – isolated-word recognition (39 MFCC + GMM-HMM, 52 words)

> **Cập nhật 08/12/2026:** Xem hướng dẫn môi trường `.venv-bt4` (Python 3.11.9, `scikit-learn 1.9.1`), sửa lỗi plotter `plot_hmm_states.py --task bt4`, checklist chấm Test thi và diễn giải EM tại [`README_BT4_UPDATE.md`](README_BT4_UPDATE.md).

Windows PowerShell, from the repo root (`.venv` with requirements installed):

```powershell
$env:PYTHONPATH = 'src'
$testDir = 'D:\DeThi\BT4_Test'
$output = "outputs/bt4/test_$(Get-Date -Format 'yyyyMMdd_HHmmss_ffffff')"
.\.venv\Scripts\python.exe -m xltn.bt4.cli predict --model models/bt4/model.pkl --wav-root "$testDir" --output "$output"
```

Set `$testDir` to the folder supplied for the exam. The repository includes the trained model.

## Kết quả đã lưu

| Thư mục | Nội dung |
|---|---|
| `experiments/bt4/cv_verified/` | Bảng accuracy của 18 cấu hình, heatmap, thông tin đầu vào và dự đoán từng WAV của cấu hình thắng S8_M3. Cấu hình này đạt 807/1.040 trên 5 fold tách theo người nói. |
| `experiments/bt4/figures/` | Phân tích cắt khoảng lặng, kết quả từng fold và các cặp từ nhầm nhiều nhất. |
| `experiments/bt4/fit_verified/` | Lịch sử EM dạng CSV và đồ thị hội tụ khi huấn luyện lại trên toàn bộ tập Train. Bản JSON chi tiết được giữ cục bộ. |
| `experiments/bt4/train_demo/` | Ví dụ dự đoán, ma trận nhầm lẫn và Viterbi khi chấm lại tập Train. Accuracy trên tập này là 1.038/1.040. |

Git lưu bộ kết quả trong bảng cùng mô hình dùng để demo. Khi chấm WAV bằng `run_bt4.py` hoặc notebook, mỗi lần chạy có một thư mục riêng trong `outputs/bt4/`, với tiền tố `train_` hoặc `test_` và thời điểm chạy.

## Huấn luyện lại

Chọn thư mục mới cho mỗi lần chạy CV. Phần kiểm tra nguồn gốc của CV đối chiếu cả phiên bản môi trường.

```powershell
$env:PYTHONPATH = 'src'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$runId = Get-Date -Format 'yyyyMMdd_HHmmss'
$cvDir = "experiments/bt4/cv_retrain_$runId"
$fitDir = "experiments/bt4/fit_retrain_$runId"
# 1) Model selection: nStates 3..8 x nMixes 1..3, N_MFCC=39, 5 speaker-held-out folds (4 speakers each)
.\.venv\Scripts\python.exe -m xltn.bt4.cli cv --output "$cvDir"

# 2) Refit on all 20 speakers after CV succeeds
if ($LASTEXITCODE -eq 0) {
    .\.venv\Scripts\python.exe -m xltn.bt4.cli fit --selection "$cvDir/selection.json" --output "$fitDir"
}
```

## Notes
- **Silence trimming:** Detector D1 (`words`, 40 ms padding) trims leading/trailing silence into a single continuous speech span before 39-dim MFCC extraction. Run `python -m xltn.bt4.analysis crop --output experiments/bt4/figures` for waveform evidence and dataset-wide trimming statistics.
- **Training validation & provenance:** `cv` validates the grid config (fixed `dimension=39`, distinct positive `states`/`mixtures`) and `cv`/`fit` fail fast if any of the 20 speakers × 52 words (1,040 files) are missing or duplicated. `cv` writes `provenance.json` and refuses to resume if inputs, config, or code changed. `fit` verifies `selection.json` (`valid_folds == 5` and matching DSP, data, code, and environment provenance) and embeds that provenance into `model.pkl` and `provenance.json`.
- **Resilient `predict`:** Separates WAV content errors from filename-convention errors. Corrupt/empty/unreadable WAV files with valid names are recorded as `status=FAIL`, kept in the accuracy denominator, and shown in the `FAIL` column of `confusion.png`. WAV files whose names do not match `<speaker><##>.wav` are still recognized without assigning guessed ground truth (`true_label_id=""`, excluded from labeled accuracy/confusion) and logged separately in `unrecognized_filenames.csv`. `viterbi_paths.png` samples up to 5 valid (`PASS`) predictions (preferring labeled files). Add `--loose-speaker` if test folder names do not match filename prefixes.
- **EM outputs (`fit`):** `model.pkl`, `fit_summary.json`, `em_history.csv`, `em_history.json` (all iterations & retries), `em_convergence.png` (all 52 words), `em_selected.png` (6 readable curves).
- **Tests:** Run `pytest tests/bt4 -v` (with `PYTHONPATH=src`).
- **CV analysis script:** `python -m xltn.bt4.analysis cv --cv-dir experiments/bt4/cv_verified --output experiments/bt4/figures`.
