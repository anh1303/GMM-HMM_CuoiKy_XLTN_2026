# Bài tập cuối kỳ Xử lý tiếng nói

**BT3 · 07/12/2026.** [Notebook thi](notebooks/03_BT3_MFCC_HMM_Vowel_Recognition.ipynb) và [bộ bằng chứng 26/3/3](configs/bt3/EVIDENCE.md) đã được đóng gói trên nhánh bàn giao. Các nhận xét về việc thiếu artifact bên dưới ghi nhận checkout ngày 06/12.

Tiến độ nghiệm thu, vấn đề còn mở và danh mục bàn giao external review: [REVIEW_README.md](REVIEW_README.md).

Split nguyên âm **140 file Train / 70 file Test** đã được giảng viên xác nhận đúng.

Nhận dạng năm nguyên âm **/a/, /e/, /i/, /o/, /u/** từ các file WAV, với tập huấn luyện và kiểm thử gồm những người nói khác nhau.

- **BT1:** trích xuất phổ FFT, lấy trung bình để tạo vector đại diện cho từng nguyên âm và so khớp bằng khoảng cách Euclidean. Khảo sát NFFT = 512, 1024, 2048; so sánh thêm phương án chuẩn hóa L2.
- **BT2:** thay FFT bằng MFCC13, từ một vector trung bình mỗi nguyên âm (K1) đến K-means với K = 2, 3, 4, 5. Phần nghiên cứu bổ sung kết hợp StandardScaler, bỏ c0 và so khớp từng frame bằng Hard Matching K2.

Cả hai bài dùng Weighted Histogram trên log-năng lượng để tìm vùng nguyên âm, sau đó lấy đoạn 1/3 giữa làm vùng trích xuất đặc trưng. Cách thực hiện, hình minh họa và phân tích kết quả được trình bày trong hai notebook bên dưới. Hướng dẫn BT3 nằm tại [configs/bt3/README.md](configs/bt3/README.md).

**BT4** nhận dạng 52 từ rời rạc bằng MFCC39 và GMM-HMM. Xem [lệnh chạy tập kiểm thử và danh mục kết quả BT4](configs/bt4/README.md).

## Cài đặt

Môi trường đã dùng: **Python 3.11.7**. Các phiên bản thư viện được ghi trong [requirements.txt](requirements.txt).

Từ thư mục gốc của repository:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Trên Windows, thay lệnh kích hoạt môi trường bằng `.venv\Scripts\activate`.

## Chạy BT1 và BT2

```sh
python run_bt1.py
python run_bt2.py
```

Chạy mặc định để xem cấu hình, bảng accuracy Train/Test, confusion matrix của phương pháp tốt nhất theo đề và phương án nhóm. Chương trình đọc kết quả đã lưu, mở hình tổng hợp và xuất CSV cùng hình PNG/SVG vào `outputs/bt1/` hoặc `outputs/bt2/`.

| File đầu ra | Nội dung |
|---|---|
| `train_predictions.csv` | Dự đoán từng file huấn luyện của tất cả phương pháp |
| `test_predictions.csv` | Dự đoán từng file kiểm thử của tất cả phương pháp |
| `summary.csv` | Bảng tổng hợp kết quả Train/Test |
| `figures/` | Hình vector đặc trưng, khảo sát accuracy và confusion matrix |

Các bảng dự đoán có tên file, mã người nói, nhãn thật, nhãn dự đoán và Đúng/Sai. CSV dùng UTF-8 BOM để mở bằng Excel hoặc pandas.

## Nhận dạng một WAV riêng

Truyền đường dẫn file bằng `--audio`. File đầu vào cần là **WAV mono, 16 kHz**. Có thể thêm nhãn thật để chương trình đối chiếu:

```sh
python run_bt1.py --audio /duong/dan/mau.wav --truth a
python run_bt2.py --audio /duong/dan/mau.wav --truth a
```

Khi có WAV, chương trình hiển thị thêm vùng nguyên âm, đoạn 1/3 giữa, khoảng cách đến năm nguyên âm và nhãn dự đoán. Kết quả được lưu trong `query_predictions.csv`, `query_details.json` và các hình phân tích đầu vào. Với file mới chưa có nhãn, bỏ `--truth` để chỉ xem dự đoán.

Có thể sửa trực tiếp phần cấu hình đầu `run_bt1.py` hoặc `run_bt2.py`:

| Tham số | Cách dùng |
|---|---|
| `AUDIO_PATH` | `None` để chỉ xem tổng hợp; điền đường dẫn để nhận dạng thêm WAV đó |
| `N_FFT` / `K` | Chọn NFFT hoặc K của phương pháp theo đề khi nhận dạng WAV |
| `GAIN` | Nhân biên độ tín hiệu, mặc định `1.0` |
| `ADD_NOISE`, `SNR_DB`, `NOISE_SEED` | Bật nhiễu trắng, đặt SNR và seed tạo nhiễu |
| `TRUE_LABEL` | Nhãn đối chiếu cho WAV mới: `a`, `e`, `i`, `o` hoặc `u` |
| `SHOW_CV` | Bật bảng và hình CV bổ sung, mặc định `False` |
| `SHOW_INTERMEDIATE` | Xem thêm các bước FFT/MFCC khi có WAV |
| `SHOW_FIGURES`, `SAVE_FIGURES` | Chọn hiển thị và lưu hình |

Ví dụ đổi tham số và thử ảnh hưởng của biên độ hoặc nhiễu:

```sh
python run_bt1.py --audio /duong/dan/mau.wav --parameter 1024 --gain 0.5
python run_bt2.py --audio /duong/dan/mau.wav --parameter 2 --noise --snr 10 --seed 42
```

NFFT/K chỉ thay cấu hình nhận dạng WAV của phương pháp theo đề; phương án nhóm vẫn dùng FFT512 + L2 hoặc Hard K2. Gain và nhiễu cũng chỉ áp dụng cho WAV được chọn, không làm thay đổi bảng Train/Test đã lưu.

Nếu chạy trên máy không có giao diện đồ họa, dùng:

```sh
MPLBACKEND=Agg python run_bt1.py --no-figures
MPLBACKEND=Agg python run_bt2.py --no-figures
```

Hình vẫn được lưu để xem sau. Dùng `python run_bt1.py --help` hoặc `python run_bt2.py --help` để xem các tùy chọn dòng lệnh.

## Notebook

- [BT1 — FFT và chuẩn hóa L2](notebooks/01_BT1_FFT_Vowel_Recognition.ipynb)
- [BT2 — MFCC, K-means và Hard Matching](notebooks/02_BT2_MFCC_Vowel_Recognition.ipynb)

Mở bằng VS Code hoặc Jupyter, chọn kernel của môi trường đã cài thư viện rồi chạy lần lượt các ô. Mỗi notebook có mục lục, giải thích từng bước, hình trung gian, audio và các ví dụ nhận dạng. Cấu hình WAV, gain và nhiễu nằm gần đầu notebook.

BT1 phân tích ảnh hưởng của zero-padding và NFFT đến khoảng cách Euclidean trước khi chuyển sang L2. BT2 minh họa K1 và K4 trên cùng các frame huấn luyện qua PCA 2D, rồi nối sang StandardScaler, xử lý c0 và Mean/Hard Matching. PCA chỉ dùng để vẽ; nhận dạng BT2 vẫn sử dụng MFCC13.

Notebook dùng model và kết quả đã lưu, không tự huấn luyện lại. Hình được xuất vào `outputs/notebooks/`.

## Dữ liệu và kết quả

Dữ liệu nguyên âm trong repository gồm **140 file Train của 28 người nói** và **70 file Test của 14 người nói**, mỗi người có năm nguyên âm. Số lượng này khác mô tả 105 file mỗi tập trong đề; bài làm giữ nguyên bộ dữ liệu được cung cấp và tính kết quả theo số file thực tế.

| Bài | Phương pháp | Train (%) | Test (%) |
|---|---|---:|---:|
| BT1 | FFT thô, NFFT 512 / 1024 / 2048 | 72,86 | 80,00 |
| BT1 | FFT512 + L2 theo lần phát âm/lớp | 90,71 | 87,14 |
| BT2 | MFCC trung bình K1 | 76,43 | 78,57 |
| BT2 | K-means K2 | 85,71 | 88,57 |
| BT2 | K-means K3 | 87,86 | 87,14 |
| BT2 | K-means K4 | 94,29 | 91,43 |
| BT2 | K-means K5 | 94,29 | 90,00 |
| BT2 | StandardScaler + bỏ c0 + Hard K2 | 96,43 | 85,71 |

Ở BT1, ba NFFT cho cùng dự đoán trên toàn bộ Train và Test; L2 giúp tăng accuracy trên cả hai tập. Ở BT2, K4 đạt Test cao nhất trong khảo sát K2–5, hơn K5 một file đúng. Phương án Hard K2 chưa vượt K4 trên Test.

Train là kết quả chấm lại dữ liệu đã dùng để học, còn Test gồm những người nói riêng. CV phục vụ quá trình phát triển và được giữ trong phần phân tích bổ sung của notebook; có thể xem thêm từ terminal bằng `--show-cv`.

## Huấn luyện hoặc đánh giá lại

Để học lại một phương pháp từ dữ liệu Train, chọn tên phương pháp và một đường dẫn output mới:

```sh
python scripts/train_vowels.py --method baseline_fft_512 --output /tmp/fft512.pkl
python scripts/train_vowels.py --method mfcc_suppress_c0 --output /tmp/mfcc_hard_k2.pkl
```

Các tên khác gồm `baseline_fft_1024`, `baseline_fft_2048`, `fft_utterance_l2` và `baseline_mfcc_1` đến `baseline_mfcc_5`. Có thể thêm `--fold 0` đến `--fold 4` để học một lượt tách người nói. Script từ chối ghi đè checkpoint đã tồn tại.

Đánh giá bằng model đã lưu:

```sh
PYTHONPATH=src python scripts/evaluate_vowels.py --authorized-official --split-confirmed
```

Lệnh này mặc định dùng lại kết quả tương thích đã có. Chỉ thêm `--rerun` khi muốn tính lại dự đoán toàn tập. Xem thêm tại [scripts/README.md](scripts/README.md).

## Thư mục chính

Xem [cấu trúc BT1–BT2 và hướng dẫn bảo trì](configs/vowels/README.md) để xác định nơi sửa mã, cấu hình và các kết quả cần giữ.

| Thư mục | Nội dung |
|---|---|
| `src/xltn/` | Mã xử lý tín hiệu, trích xuất đặc trưng, mô hình và hiển thị kết quả |
| `configs/vowels/` | Cấu hình BT1–BT2 và đường dẫn model |
| `notebooks/` | Bài trình bày từng bước và kết quả đã lưu |
| `Data/` | Bộ dữ liệu nguyên âm |
| `preflight/` | Manifest, cách chia nhóm và dữ liệu từ rời rạc |
| `models/vowels/` | Model BT1–BT2 học trên toàn bộ Train |
| `experiments/` | Kết quả Train/Test, CV, model theo fold và các đối chứng |
| `scripts/` | Lệnh huấn luyện, đánh giá lại |
| `docs/`, `references/` | Yêu cầu bài tập và tài liệu tham khảo |
| `outputs/` | CSV và hình sinh ra khi chạy, không đưa vào Git |
