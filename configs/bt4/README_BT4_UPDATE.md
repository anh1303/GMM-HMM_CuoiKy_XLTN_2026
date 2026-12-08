# BT4 · Ghi chú cập nhật và khắc phục (08/12/2026)

Tài liệu này bổ sung các cập nhật kỹ thuật, môi trường, kiểm thử và diễn giải cho **BT4** (nhận dạng 52 từ rời rạc bằng MFCC39 + GMM-HMM), giữ nguyên nội dung các README cũ và chỉ đặt liên kết chuyển tiếp ở đầu [`configs/bt4/README.md`](README.md) và [`docs/handoff/bt4/HANDOFF_BT4_20261208.md`](../../docs/handoff/bt4/HANDOFF_BT4_20261208.md).

## 1. Tổng hợp trạng thái BT4-01 → BT4-06

| Mã | Trạng thái | Tóm tắt thực hiện |
|---|---|---|
| **BT4-01** | **Đã xử lý** | Thêm nhánh `--task bt4` trong [`scripts/plot_hmm_states.py`](../../scripts/plot_hmm_states.py): đọc `(states, mixtures) = (8, 3)`, lấy `bt4.model.DIM = 39`, kiểm tra khớp `scaler.n_features_in_`, thứ tự `bt4.model.LABELS` và kích thước 52 HMM; từ chối `final_state=True`; lọc hàng `status == "PASS"` trước khi sample; ưu tiên trường `path` từ `build_predict_rows()` (hoặc phân giải `relative_path` theo `--wav-root`); lưu ảnh riêng dạng `sample_01.png`..`sample_05.png` kèm ánh xạ `images` trong `selection.json` và giữ nguyên `file_id` gốc trong `states.csv` để tránh lỗi khi trùng tên WAV giữa nhiều thư mục; tái sử dụng `bt4.model.scores()` và `bt4.model.viterbi()`. |
| **BT4-02** | **Đã xử lý** | Nhánh `--task bt4` dùng trực tiếp `bt4.model.crop_wave()` (D1, `words`), trích MFCC từ đoạn cắt D1 và cộng `crop.start` lên trục thời gian WAV gốc. Giữ nguyên [`src/xltn/bt4/model.py`](../../src/xltn/bt4/model.py) (bảo toàn hash provenance). Đối chứng `A01.wav`: D0 cho 36 frame (`−49,44355`), D1 cho 45 frame, dự đoán `VC001`, điểm `−45,03266372` khớp CSV đã lưu, tâm frame đầu và cuối lần lượt là `0,635 s` và `1,075 s` (trong `[9920/16000, 17440/16000]`). |
| **BT4-03** | **Đã xử lý** | Tạo môi trường Windows riêng `.venv-bt4` khớp [`experiments/bt4/fit_verified/provenance.json`](../../experiments/bt4/fit_verified/provenance.json), lưu danh sách pin tại [`configs/bt4/requirements.txt`](requirements.txt) và `pip freeze` (65 dòng) tại [`configs/bt4/environment-freeze.txt`](environment-freeze.txt); bỏ qua `.venv-bt4/` trong [`.gitignore`](../../.gitignore). |
| **BT4-04** | **Đã xử lý** | Xác minh trên Git (`giap`, `main`, remote `8d2f3e0a`): hai README placeholder `experiments/bt4/README.md` và `models/bt4/README.md` **không tồn tại trên Git** (bị `.gitignore` loại trừ). Đặt liên kết bản cập nhật 08/12/2026 ngay đầu [`configs/bt4/README.md`](README.md) và [`docs/handoff/bt4/HANDOFF_BT4_20261208.md`](../../docs/handoff/bt4/HANDOFF_BT4_20261208.md) để người đọc đi từ README gốc tới đúng hướng dẫn hiện hành. |
| **BT4-05** | **Chờ Test thi** | Đã rehearsal lệnh `xltn.bt4.cli predict` trên Windows trong `.venv-bt4` (cả thư mục chuẩn speaker `A` lẫn thư mục phẳng `--loose-speaker`). Khi giảng viên cấp Test đầu buổi thi, chạy lệnh bên dưới để xuất trọn bộ kết quả và đưa vào báo cáo/slide. |
| **BT4-06** | **Đã kiểm tra & chuẩn hóa diễn giải** | Đối chiếu [`experiments/bt4/fit_verified/fit_summary.json`](../../experiments/bt4/fit_verified/fit_summary.json) và [`experiments/bt4/fit_verified/em_history.csv`](../../experiments/bt4/fit_verified/em_history.csv); chạy lại và lưu đầu ra mới của [`notebooks/04_BT4_Isolated_Word_Recognition.ipynb`](../../notebooks/04_BT4_Isolated_Word_Recognition.ipynb) bằng kernel `.venv-bt4`; đồng bộ [`docs/Phan_hoi_tung_yeu_cau_BT1_BT4.docx`](../../docs/Phan_hoi_tung_yeu_cau_BT1_BT4.docx). |

## 2. Môi trường Windows riêng cho BT4 (`.venv-bt4`)

Phiên bản khớp [`experiments/bt4/fit_verified/provenance.json`](../../experiments/bt4/fit_verified/provenance.json) (không thay đổi `.venv` dùng chung cho BT1–BT3 với `scikit-learn==1.8.0`):

- **Python:** `3.11.9` (Windows AMD64)
- **Thư viện lõi:** `numpy==2.4.6`, `scipy==1.17.1`, `soundfile==0.14.0`, `librosa==0.11.0`, `scikit-learn==1.9.1`, `hmmlearn==0.3.3`, `matplotlib==3.11.2`
- **File cài đặt:** [`configs/bt4/requirements.txt`](requirements.txt)
- **Bản `pip freeze` đã xác nhận (65 dòng):** [`configs/bt4/environment-freeze.txt`](environment-freeze.txt)

### Bước dựng môi trường mới trên Windows

Kiểm tra đúng phiên bản Python `3.11.9` trước khi tạo venv. Nếu `py -3.11` báo `No installed Python found!` (ví dụ khi Python 3.11.9 cài ngoài registry hoặc portable), dùng trực tiếp đường dẫn tới `python.exe` bản `3.11.9`:

```powershell
# 1) Xác nhận Python 3.11.9 (dùng py launcher hoặc đường dẫn trực tiếp tới python.exe)
py -3.11 -VV
# Ví dụ nếu py -3.11 không tìm thấy:
$py311 = 'D:\Python\Python311\python.exe'
& $py311 -VV

# 2) Tạo môi trường riêng .venv-bt4 và cài đặt từ file pin
& $py311 -m venv .venv-bt4
.\.venv-bt4\Scripts\python.exe -VV
.\.venv-bt4\Scripts\python.exe -m pip install -r configs\bt4\requirements.txt
.\.venv-bt4\Scripts\python.exe -m pip check
```

**Kết quả kiểm chứng trên máy Windows hiện tại (08/12/2026):**
- Dựng mới `.venv-bt4` từ `D:\Python\Python311\python.exe` (`Python 3.11.9 AMD64`) và cài trực tiếp từ `configs\bt4\requirements.txt`: `pip check` trả `No broken requirements found.`, `pip freeze` khớp đủ 65 dòng trong [`configs/bt4/environment-freeze.txt`](environment-freeze.txt).
- Nạp [`models/bt4/model.pkl`](../../models/bt4/model.pkl): **0 cảnh báo** (hết `InconsistentVersionWarning`).
- Chấm lại toàn bộ **1.040/1.040 WAV Train**: `1.038/1.040 = 99,81%`, `0` lỗi kỹ thuật, **0 lệch nhãn**, `max |score_diff| = 1,421e-14` so với [`experiments/bt4/train_demo/predictions_named.csv`](../../experiments/bt4/train_demo/predictions_named.csv).
- Bộ kiểm thử `pytest tests/bt4 -v` trong `.venv-bt4`: **13 passed, 0 warnings** (gồm test hồi quy mới `test_plot_hmm_states_bt4_build_predict_rows_fail_and_duplicate_stems` trong [`tests/bt4/test_fixes.py`](../../tests/bt4/test_fixes.py)).

**Lưu ý về hash `src/xltn/features.py`:** Hash hiện tại khác hash ghi trong `cv_verified/selection.json` cũ do hai bổ sung riêng cho BT3 (`center_c0` mặc định `False`, `warp_factor=1.0`). Với BT4 cả hai nhánh là no-op nên **`predict` dùng checkpoint hiện có không cần huấn luyện lại**. Nếu cần huấn luyện lại trên mã sau pull, **bắt buộc chạy CV vào thư mục mới trước `fit`** (giữ nguyên guard provenance).

## 3. Lệnh rehearsal, chấm Test thi và plotter Viterbi dùng chung

### Chấm bằng CLI chính (`xltn.bt4.cli predict`)

```powershell
$env:PYTHONPATH = 'src'
$testDir = 'D:\DeThi\BT4_Test'   # Hoặc Data/Dataset_NhanDangTuRoiRac/train/A khi rehearsal
$output = "outputs/bt4/test_$(Get-Date -Format 'yyyyMMdd_HHmmss_ffffff')"
.\.venv-bt4\Scripts\python.exe -m xltn.bt4.cli predict `
  --model models/bt4/model.pkl `
  --wav-root "$testDir" `
  --output "$output"
```

**Checklist ngay trong buổi thi:**
1. Kiểm tra dòng terminal in ra số mẫu có nhãn (`labeled`), số tên không nhận dạng được (`unknown-name`), số lỗi xử lý (`fail`) và danh sách `viterbi samples`; đối chiếu tổng số WAV (`n_samples`) trong `metrics.json`.
2. Nếu thư mục Test là thư mục phẳng hoặc tên thư mục con khác tiền tố file, chạy lại vào thư mục output mới với cờ `--loose-speaker`.
3. Kiểm tra đủ các file đầu ra trong cùng thư mục `$output`:
   - `predictions.csv`, `predictions_named.csv`, `metrics.json`, `confusion_counts.csv`, `confusion.png`, `viterbi_paths.png` (và `unrecognized_filenames.csv` nếu có tên file không khớp `<speaker><##>.wav`).
4. `viterbi_paths.png` được tạo khi có **ít nhất 1 mẫu `PASS`** và hiển thị **tối đa 5 mẫu** (`seed=0`, trục thời gian trên đoạn crop D1, trạng thái `0..7`). Nếu có ít nhất 5 WAV xử lý thành công, kiểm tra hình có đủ 5 mẫu Test.

### Dùng script Viterbi chung (`scripts/plot_hmm_states.py --task bt4`)

Với `--task bt4`, script phân giải đường dẫn WAV theo thứ tự: ưu tiên cột `path` do `build_predict_rows()` xuất sẵn; nếu manifest chỉ có `relative_path` thì phân giải theo `--wav-root` (hoặc thư mục hiện tại nếu bỏ qua `--wav-root`). Ảnh từng mẫu được lưu dạng `sample_01.png`..`sample_05.png` (ghi ánh xạ `file_id → image` trong `selection.json`), còn `states.csv` giữ nguyên `file_id` gốc để khớp với CSV dự đoán kể cả khi trùng tên WAV giữa nhiều thư mục con.

Ví dụ tạo manifest bằng đúng `$testDir` và cùng chế độ strict/loose với lần chấm rồi chạy plotter:

```powershell
$env:PYTHONPATH = 'src'
$loose = 'false'   # Đổi thành 'true' nếu lần chấm dùng --loose-speaker
$manifest = "$output/manifest.csv"
.\.venv-bt4\Scripts\python.exe -c "import csv, sys; from xltn.bt4 import data; labels = data.load_labels(); rows, _ = data.build_predict_rows(sys.argv[1], labels, strict_speaker=(sys.argv[3].lower() != 'true')); f = open(sys.argv[2], 'w', encoding='utf-8', newline=''); w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows); f.close()" "$testDir" "$manifest" "$loose"
.\.venv-bt4\Scripts\python.exe scripts\plot_hmm_states.py `
  --task bt4 --seed 42 `
  --model models/bt4/model.pkl `
  --manifest "$manifest" `
  --predictions "$output/predictions_named.csv" `
  --wav-root "$testDir" `
  --output "$output/viterbi_wav5"
```

*(Không dùng `preflight/manifests/train_words.csv` trực tiếp vì file đó dùng ID `train_word_0001`, không khớp quy tắc `file_id` kiểu `A01` của CLI.)*

## 4. Liên kết nhanh tới bộ kết quả đã lưu

- **Model bàn giao:** [`models/bt4/model.pkl`](../../models/bt4/model.pkl) (`S8/M3`, 52 HMM, MFCC39, D1 crop)
- **CV 5-fold (18 cấu hình):** [`experiments/bt4/cv_verified/`](../../experiments/bt4/cv_verified/) — winner `S8/M3` đạt **807/1.040 = 77,60%** (macro-F1 77,93%, 0 lỗi kỹ thuật). Lưu ý `nStates = 8` nằm ở biên trên dải khảo sát `3..8`, chưa chứng minh tối ưu toàn cục ngoài lưới.
- **Hình & bảng phân tích D1 / CV:** [`experiments/bt4/figures/`](../../experiments/bt4/figures/)
- **Refit toàn bộ Train & EM:** [`experiments/bt4/fit_verified/`](../../experiments/bt4/fit_verified/) (`em_history.csv`, `fit_summary.json`, `provenance.json`, `em_convergence.png`, `em_selected.png`; `em_history.json` chỉ lưu cục bộ ngoài Git)
- **Train demo:** [`experiments/bt4/train_demo/`](../../experiments/bt4/train_demo/) — **1.038/1.040 = 99,81%** (chỉ lưu `predictions_named.csv`, không có `predictions.csv`; không thay thế kết quả Test thi)
- **Script & Notebook demo:** [`run_bt4.py`](../../run_bt4.py), [`notebooks/04_BT4_Isolated_Word_Recognition.ipynb`](../../notebooks/04_BT4_Isolated_Word_Recognition.ipynb)

## 5. Phân tích định lượng EM (`fit_verified/em_history.csv`)

- **18/52 lớp** dừng theo tiêu chí ổn định tham số `map_parameter_stable` (gồm `VC035`, `VC051` đạt đúng vòng 50).
- **34/52 lớp** dừng tại giới hạn `max_iter = 50` (`iteration_cap`). Tại vòng 50 có **21/34 lớp** đạt `|delta_ll_per_frame| <= 1e-4` nhưng chỉ **2/34 lớp** đạt đồng thời `max_parameter_change <= 1e-3`; còn **8 lớp** vẫn biến động rõ ở 5 vòng cuối (`max |delta_ll_per_frame| > 1e-3`, nổi bật `VC052` *Thổ địa*, `VC014` *Tới*, `VC006` *Cuối*).
- **15/34 lớp** chạm giới hạn có bước `delta_ll_per_frame < 0` trong 5 vòng cuối, với khoảng thực tế từ **`−2,75 × 10⁻⁴`** (`VC047`) đến **`−8,88 × 10⁻⁸`** (`VC041`). Biến động này phù hợp với việc theo dõi log-likelihood dữ liệu thuần khi bước cập nhật M-step có chuẩn hóa MAP và variance floor (`FlooredGMMHMM`).
- **5/52 lớp** (`VC009`, `VC011`, `VC039`, `VC050`, `VC051`) retry 1 lần (tăng regularization 10×) và giữ lại kèm `occupancy_warning: component_occupancy_below_one_frame` (cả 5 đều dừng `map_parameter_stable`).
- Nếu thử tăng `max_iter` về sau: tạo bản sao cấu hình riêng (không sửa trực tiếp [`configs/dsp_baseline.json`](../dsp_baseline.json) dùng chung với BT3), đánh giá trên đủ 5 fold và so sánh với `S8/M3` trước khi chọn checkpoint mới.
