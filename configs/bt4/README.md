# BT4 – Nhận dạng từ rời rạc (MFCC39 + GMM-HMM, 52 từ)

## Môi trường

Sử dụng môi trường riêng `.venv-bt4` trên Windows với **Python 3.11.9** và các phiên bản thư viện khóa tại [`configs/bt4/requirements.txt`](requirements.txt) (danh sách `pip freeze` tại [`configs/bt4/environment-freeze.txt`](environment-freeze.txt)).

```powershell
py -3.11 -m venv .venv-bt4
.\.venv-bt4\Scripts\python.exe -m pip install -r configs\bt4\requirements.txt
```

## Chấm tập kiểm thử

Chạy từ thư mục gốc repository trên PowerShell (thay `$testDir` bằng thư mục Test):

```powershell
$env:PYTHONPATH = 'src'
$testDir = 'D:\DeThi\BT4_Test'
$output = "outputs/bt4/test_$(Get-Date -Format 'yyyyMMdd_HHmmss_ffffff')"
.\.venv-bt4\Scripts\python.exe -m xltn.bt4.cli predict --model models/bt4/model.pkl --wav-root "$testDir" --output "$output"
```

Thêm `--loose-speaker` nếu thư mục Test là thư mục phẳng hoặc tên thư mục con không khớp tiền tố tên file WAV.

Thư mục `$output` chứa `predictions.csv`, `predictions_named.csv`, `metrics.json`, `confusion_counts.csv` và `confusion.png`. Nếu có mẫu nhận dạng thành công, chương trình lưu thêm `viterbi_paths.png` cho tối đa 5 mẫu (`seed=0`). Các WAV không suy ra được nhãn thật từ tên file được ghi riêng trong `unrecognized_filenames.csv`. Nếu toàn bộ WAV đều thiếu nhãn thật, độ chính xác hiển thị `N/A`. Có thể chạy demo qua [`run_bt4.py`](../../run_bt4.py) hoặc [notebook BT4](../../notebooks/04_BT4_Isolated_Word_Recognition.ipynb).

### Vẽ chuỗi trạng thái Viterbi kèm waveform

Chạy sau bước dự đoán. Nếu bước đó dùng `--loose-speaker`, đổi `strict_speaker=True` thành `strict_speaker=False` khi tạo manifest dưới đây.

```powershell
$env:PYTHONPATH = 'src'
$manifest = "$output/manifest.csv"
.\.venv-bt4\Scripts\python.exe -c "import csv, sys; from xltn.bt4 import data; labels = data.load_labels(); rows, _ = data.build_predict_rows(sys.argv[1], labels, strict_speaker=True); f = open(sys.argv[2], 'w', encoding='utf-8', newline=''); w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows); f.close()" "$testDir" "$manifest"
.\.venv-bt4\Scripts\python.exe scripts\plot_hmm_states.py --task bt4 --seed 42 --model models/bt4/model.pkl --manifest "$manifest" --predictions "$output/predictions_named.csv" --wav-root "$testDir" --output "$output/viterbi_wav5"
```

## Kết quả đã lưu

- **Mô hình:** [`models/bt4/model.pkl`](../../models/bt4/model.pkl) — `S8_M3` (`8` trạng thái, `3` Gaussian/trạng thái, `39` chiều MFCC, phân đoạn khoảng lặng `D1/words`, `98.540` tham số).
- **5-fold CV tách người nói (`nStates 3..8 × nMixes 1..3`, 18 cấu hình):** `S8_M3` đạt **807/1.040 (77,60%)**, macro-F1 **77,93%**, độ lệch chuẩn mẫu giữa 5 fold **4,43 điểm %**, `0` lỗi kỹ thuật.
- **Refit toàn bộ Train (20 người nói, 1.040 WAV):** `18/52` lớp dừng theo `map_parameter_stable`, `34/52` lớp dừng tại giới hạn `max_iter = 50` (`iteration_cap`), `5/52` lớp (`VC009`, `VC011`, `VC039`, `VC050`, `VC051`) retry 1 lần và giữ kèm `occupancy_warning`.
- **Chấm lại tập Train (demo, không thay thế Test):** **1.038/1.040 (99,81%)**, macro-F1 **99,81%**, `0` lỗi kỹ thuật.

| Đường dẫn | Nội dung |
|---|---|
| `models/bt4/model.pkl` | Mô hình `S8_M3` huấn luyện trên toàn bộ 20 người nói |
| `experiments/bt4/cv_verified/` | Bảng `summary.csv` 18 cấu hình, `accuracy_grid.png`, `selection.json`, `provenance.json` và dự đoán/metrics của `S8_M3` |
| `experiments/bt4/figures/` | Thống kê và hình minh họa cắt khoảng lặng D1, kết quả từng fold và các cặp từ nhầm nhiều nhất |
| `experiments/bt4/fit_verified/` | Lịch sử EM (`em_history.csv`), `fit_summary.json`, `provenance.json`, `em_selected.png` và `em_convergence.png` |
| `experiments/bt4/train_demo/` | Kết quả chấm lại tập Train: `predictions_named.csv`, `metrics.json`, `confusion_counts.csv`, `confusion.png`, `viterbi_paths.png` |

## Huấn luyện lại từ đầu

Dùng thư mục mới trong `outputs/bt4/` để giữ nguyên mô hình và kết quả đã nộp. Chọn giá trị khác cho `$run` khi muốn chạy một lượt độc lập.

```powershell
$env:PYTHONPATH = 'src'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$run = 'outputs/bt4/refit_01'

# 1) 5-fold CV trên lưới configs/bt4/grid.json (states 3..8 x mixtures 1..3, N_MFCC=39)
.\.venv-bt4\Scripts\python.exe -m xltn.bt4.cli cv --output "$run/cv" --config configs/bt4/grid.json

# 2) Refit cấu hình thắng trên toàn bộ 20 người nói và xuất đồ thị EM
.\.venv-bt4\Scripts\python.exe -m xltn.bt4.cli fit --selection "$run/cv/selection.json" --output "$run/fit"

# 3) Xuất thống kê D1, phân tích CV và Train demo
.\.venv-bt4\Scripts\python.exe -m xltn.bt4.analysis crop --output "$run/figures"
.\.venv-bt4\Scripts\python.exe -m xltn.bt4.analysis cv --cv-dir "$run/cv" --output "$run/figures"
.\.venv-bt4\Scripts\python.exe -m xltn.bt4.cli predict --model "$run/fit/model.pkl" --wav-root Data/Dataset_NhanDangTuRoiRac/train --output "$run/train_demo"
```

## Kiểm thử

```powershell
$env:PYTHONPATH = 'src'
.\.venv-bt4\Scripts\python.exe -m pytest tests/bt4 -v
```
