# Bài tập cuối kỳ Xử lý tiếng nói

Nhóm thực hiện bốn bài nhận dạng tiếng nói không phụ thuộc người nói, từ so khớp đặc trưng FFT, MFCC đến mô hình GMM-HMM. Repo lưu mã nguồn, bộ dữ liệu, mô hình đã huấn luyện và kết quả của từng bài.

Thầy có thể xem cách làm và kết quả trong các notebook, hoặc chạy chương trình theo hướng dẫn bên dưới. Các mô hình đã được lưu sẵn nên có thể nhận dạng ngay sau khi cài thư viện.

| Bài | Phương pháp nhóm thực hiện | Kết quả |
|---|---|---|
| BT1 | FFT, NFFT 512/1024/2048; so sánh thêm chuẩn hoá L2 | FFT thô 56/70 (80,00%) Test; FFT512+L2 61/70 (87,14%) |
| BT2 | MFCC13, mẫu trung bình và K-means K2–K5 | K4 theo đề 64/70 (91,43%) Test; Hard K2 bổ sung 60/70 (85,71%) |
| BT3 | Chuỗi MFCC và GMM-HMM; C0 centering, VTLP, semi-tied và final-state decoding | CV 134/140 (95,71%); mô hình 26/3/3 dùng để trình bày đạt 69/70 (98,57%) Test |
| BT4 | MFCC39 và GMM-HMM cho 52 từ rời rạc | S8/M3 đạt 807/1.040 (77,60%) CV; chấm lại Train đạt 1.038/1.040 (99,81%); chờ Test thi |

Ở **BT3**, cấu hình 26/4/1 được chọn theo quy tắc xếp hạng CV. Cấu hình 26/3/3 có cùng số mẫu đúng trên CV và được nhóm chọn tạm để trình bày sau khi so sánh kết quả Test; vì vậy kết quả 69/70 có sử dụng thông tin từ lần so sánh này. Ở **BT4**, nhóm mới có kết quả CV và chấm lại Train, còn kết quả Test sẽ bổ sung khi nhận dữ liệu thi.

## Dữ liệu

| Dữ liệu | Vị trí | Quy mô |
|---|---|---|
| Nguyên âm Train | `Data/Dataset_vowels/NguyenAmHuanLuyen-16k/` | 140 WAV, 28 người nói |
| Nguyên âm Test | `Data/Dataset_vowels/NguyenAmKiemThu-16k/` | 70 WAV, 14 người nói khác Train |
| Từ rời rạc Train | `Data/Dataset_NhanDangTuRoiRac/train/` | 20 người A–T, mỗi người 52 từ, tổng 1.040 WAV |
| Nhãn từ | `Data/Dataset_NhanDangTuRoiRac/TextLabels.docx` | Mã VC001–VC052 và nội dung từ |
| Danh sách file và cách chia tập | `preflight/manifests/` | Đường dẫn WAV, nhãn, mã kiểm tra file và nhóm người nói của từng fold |

Tập nguyên âm gồm **140 file huấn luyện và 70 file kiểm thử**, theo cách chia đã được giảng viên xác nhận. Các file WAV trong bộ dữ liệu là âm thanh mono, tần số lấy mẫu 16 kHz. Tập kiểm thử BT4 sẽ được giảng viên cung cấp đầu buổi thi.

## Cài đặt môi trường

Các lệnh dưới đây được chạy từ thư mục gốc của repo. Nhóm dùng Python 3.11 cho BT1–BT3. Riêng BT4 dùng một môi trường khác để khớp phiên bản thư viện lúc huấn luyện mô hình.

### BT1 đến BT3

macOS/Linux:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = 'src'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
```

### BT4

Mô hình BT4 được huấn luyện trên Windows với Python **3.11.9** và scikit-learn **1.9.1**. Tạo môi trường riêng cho bài này bằng Python 3.11.9:

```powershell
py -3.11 -VV
py -3.11 -m venv .venv-bt4
.\.venv-bt4\Scripts\python.exe -m pip install -r configs\bt4\requirements.txt
.\.venv-bt4\Scripts\python.exe -m pip check
$env:PYTHONPATH = 'src'
```

Nếu máy không tìm thấy lệnh `py`, thay `py -3.11` bằng đường dẫn tới `python.exe` bản 3.11.9. Nhóm đã lưu danh sách phiên bản thư viện và các bước chạy thử trong [hướng dẫn BT4](configs/bt4/README_BT4_UPDATE.md). Môi trường BT4 đã được kiểm tra trên Windows; nếu chạy trên macOS/Linux, cần kiểm tra lại việc cài các phiên bản này.

## Chạy BT1 và BT2

Trong môi trường BT1–BT3:

```sh
python run_bt1.py
python run_bt2.py
```

Khi chạy mặc định, chương trình đọc kết quả Train/Test đã lưu, in bảng tổng hợp, mở hình minh hoạ và xuất CSV cùng hình PNG/SVG vào `outputs/bt1/` hoặc `outputs/bt2/`. Bước này không huấn luyện lại mô hình. Nếu chạy trên máy không có giao diện, thêm `--no-figures` và đặt `MPLBACKEND=Agg` khi cần.

Nhận dạng một WAV cụ thể:

```sh
python run_bt1.py --audio /duong/dan/mau.wav --truth a
python run_bt2.py --audio /duong/dan/mau.wav --truth a
```

Tham số `--truth` là nhãn thật để đối chiếu Đúng/Sai; có thể bỏ nếu file chưa có nhãn. Với BT1, thêm `--parameter 512`, `1024` hoặc `2048` để chọn NFFT. Với BT2, dùng `--parameter` từ 1 đến 5 để chọn K.

Có thể sửa trực tiếp `AUDIO_PATH`, `N_FFT`/`K` và `SHOW_FIGURES` ở đầu file chạy. Các tùy chọn gain và nhiễu dùng để thử trên WAV được chọn, còn bảng Train/Test vẫn giữ kết quả đã lưu. Chạy với `--help` để xem đầy đủ tùy chọn.

## Chạy BT3

Dùng môi trường BT1–BT3 và chọn tên thư mục mới cho mỗi lần chạy. Ví dụ dưới đây nhận dạng tập Test nguyên âm bằng mô hình đã lưu:

```sh
python -m xltn.bt3.cli predict --model models/bt3/semi_tied_D26_S3_M3.pkl --manifest preflight/manifests/test_vowels_integrity.csv --allow-official-test --output experiments/bt3/demo_01/predict
python -m xltn.bt3.cli evaluate --predictions experiments/bt3/demo_01/predict/predictions.csv --output experiments/bt3/demo_01/evaluate
python scripts/plot_hmm_states.py --task bt3 --seed 42 --model models/bt3/semi_tied_D26_S3_M3.pkl --manifest preflight/manifests/test_vowels_integrity.csv --predictions experiments/bt3/demo_01/predict/predictions.csv --output experiments/bt3/demo_01/viterbi
```

Ba lệnh lần lượt nhận dạng từng file, tính độ chính xác và ma trận nhầm lẫn, rồi vẽ chuỗi trạng thái Viterbi của năm mẫu. Danh sách mẫu và trạng thái từng khung được lưu cùng hình.

Có thể xem trực tiếp [kết quả BT3 đã lưu](configs/bt3/EVIDENCE.md). Các bước chạy CV và huấn luyện lại mô hình được trình bày trong [hướng dẫn BT3](configs/bt3/README.md).

## Chạy BT4 với tập kiểm thử

Dùng môi trường BT4 và thay `$testDir` bằng đường dẫn thư mục kiểm thử được cung cấp:

```powershell
$env:PYTHONPATH = 'src'
$testDir = 'D:\DeThi\BT4_Test'
$output = "outputs/bt4/test_$(Get-Date -Format 'yyyyMMdd_HHmmss_ffffff')"
.\.venv-bt4\Scripts\python.exe -m xltn.bt4.cli predict --model models/bt4/model.pkl --wav-root "$testDir" --output "$output"
```

Nếu các WAV nằm chung trong một thư mục, hoặc tên thư mục người nói khác tiền tố tên file, thêm `--loose-speaker`. Để chạy thử trước buổi thi, có thể đặt `$testDir` thành `Data/Dataset_NhanDangTuRoiRac/train/A`; kết quả khi đó là chấm lại một phần tập Train.

Kết quả được lưu trong thư mục `$output`:

| File | Nội dung |
|---|---|
| `predictions_named.csv` | Từ dự đoán của từng WAV, nhãn thật và Đúng/Sai |
| `metrics.json` | Độ chính xác, số mẫu có nhãn và số lỗi xử lý |
| `confusion.png` | Ma trận nhầm lẫn giữa các từ |
| `viterbi_paths.png` | Chuỗi trạng thái Viterbi của tối đa 5 mẫu hợp lệ |

Nếu tên file không theo quy ước, chương trình vẫn nhận dạng nhưng để trống nhãn thật và ghi riêng số mẫu chưa đối chiếu được. Khi chạy Test, cần kiểm tra số WAV đã đọc, số mẫu có nhãn và số lỗi xử lý trong `metrics.json`. Xem thêm [hướng dẫn BT4](configs/bt4/README_BT4_UPDATE.md) để vẽ Viterbi kèm waveform.

Có thể chạy bằng `run_bt4.py` hoặc notebook BT4. Chọn Python của môi trường BT4 và sửa `TEST_DIR` trước khi chạy.

## Notebook và các thư mục kết quả

Mỗi notebook trình bày từng bước thực hiện, hình minh hoạ và kết quả của bài tương ứng. Mở bằng VS Code hoặc Jupyter, chọn kernel đã cài thư viện rồi chạy lần lượt các ô:

- [BT1 FFT](notebooks/01_BT1_FFT_Vowel_Recognition.ipynb).
- [BT2 MFCC và K-means](notebooks/02_BT2_MFCC_Vowel_Recognition.ipynb).
- [BT3 MFCC và HMM](notebooks/03_BT3_MFCC_HMM_Vowel_Recognition.ipynb).
- [BT4 nhận dạng từ rời rạc](notebooks/04_BT4_Isolated_Word_Recognition.ipynb).

| Nội dung | Nơi tra cứu |
|---|---|
| Đề và tài liệu tham khảo | `docs/`, `references/` |
| Mã nguồn của nhóm | `src/xltn/`, `scripts/`, các file `run_bt*.py` |
| Cấu hình và mô hình BT1/BT2 | `configs/vowels/delivery_registry.json`, `models/vowels/` |
| Kết quả BT1/BT2 | `experiments/bt1_bt2/final/`, `experiments/bt2/` |
| Mô hình và kết quả BT3 | `models/bt3/`, `experiments/bt3/semi_tied_full/` |
| Mô hình và kết quả BT4 | `models/bt4/`, `experiments/bt4/{cv_verified,fit_verified,train_demo,figures}/` |
| Tests | `tests/` |
| Đầu ra mỗi lần chạy | `outputs/`, không đưa vào Git |

Các lệnh huấn luyện và đánh giá lại BT1/BT2 nằm trong [hướng dẫn scripts](scripts/README.md). Phần [cấu trúc BT1/BT2](configs/vowels/README.md) giải thích vai trò các module và vị trí lưu kết quả.

## Ghi chú của nhóm

Nhóm đã có chương trình và kết quả cho BT1–BT3. BT4 đã hoàn thành phần huấn luyện, chọn cấu hình và chạy thử; kết quả trên tập kiểm thử sẽ được cập nhật trong buổi thi. Các điểm cần rà soát thêm được nhóm ghi riêng để thuận tiện theo dõi:

- [Tổng kết tiến độ](REVIEW_README.md).
- [Ghi chú BT3 ngày 08/12](docs/handoff/bt3/HANDOFF_BT3_20261208.md).
- [Ghi chú BT4 ngày 08/12](docs/handoff/bt4/HANDOFF_BT4_20261208.md).
- [Đối chiếu từng yêu cầu trong đề](docs/Phan_hoi_tung_yeu_cau_BT1_BT4.docx), dùng để nhóm kiểm tra và cập nhật bài làm.

Để chạy các bài kiểm tra, cài thêm `pytest` trong môi trường tương ứng rồi chạy:

```sh
python -m pytest tests/presentation tests/bt3 -q
# Trong môi trường BT4 riêng
python -m pytest tests/bt4 -q
```
