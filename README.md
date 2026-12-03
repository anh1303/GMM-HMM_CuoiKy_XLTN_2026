# XLTN cuối kỳ — Nhận dạng nguyên âm

Hai entrypoints trình diễn duy nhất:

```sh
python run_bt1.py
python run_bt2.py
```

## Cài môi trường

Đã kiểm tra với Python 3.11.7; yêu cầu Python >=3.11. Tạo môi trường và cài dependencies:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Chạy các lệnh từ thư mục gốc repository, trong môi trường Python đã cài requirements. Source, notebook và run scripts dùng chung engine `xltn.presentation.runtime` và numerical module `xltn.vowels.frontend`.

## Cấu hình chạy

Sửa cấu hình đầu `run_bt1.py`/`run_bt2.py`: `AUDIO_PATH`, `N_FFT` hoặc `K`, `GAIN`, `ADD_NOISE`, `SNR_DB`, `NOISE_SEED`, `TRUE_LABEL`, `MODE`, `SHOW_CV`, `SHOW_FIGURES`, `SHOW_INTERMEDIATE`, `SAVE_FIGURES`.

- `AUDIO_PATH=None`: chỉ tổng hợp Train/Test đã lưu; không chọn mẫu minh họa hay đọc WAV để nhận dạng.
- Cung cấp `AUDIO_PATH` hoặc `--audio`: nhận dạng thêm đúng WAV đó. NFFT/K và MODE chỉ chọn phương pháp nhận dạng WAV; bảng toàn tập vẫn có đủ các phương pháp đã khảo sát. Phương án nhóm giữ FFT512 + L2 và StandardScaler + bỏ c0 + Hard K2.
- WAV thuộc train dùng mô hình đã loại nhóm người nói tương ứng; test hoặc WAV ngoài manifest dùng mô hình học từ toàn bộ train. WAV ngoài manifest chỉ có Đúng/Sai nếu cung cấp `TRUE_LABEL` hoặc `--truth`.
- Gain/AWGN chỉ áp dụng WAV được chọn, sau đó tính lại phân đoạn và đặc trưng. Kết quả Train/Test đã lưu không thay đổi.
- `SHOW_CV=False` mặc định. Bật `SHOW_CV=True` hoặc `--show-cv` để xem thêm CV tách người nói; kết quả chính luôn là Train/Test. Notebook vẫn có tùy chọn `RESULT_SET` để đọc kết quả development và toàn bộ ví dụ hiện có.

```sh
python run_bt1.py --audio /path/to/new.wav --parameter 1024 --gain 0.5 --truth a
python run_bt2.py --audio /path/to/new.wav --parameter 2 --noise --snr 10 --seed 42
python run_bt2.py --show-cv --no-figures
```

Terminal chỉ in cấu hình, một bảng Train/Test có phân biệt mức phương pháp, hai confusion matrix Test và nhận xét ngắn. Dự đoán từng file được xuất thành `train_predictions.csv` (140 dòng), `test_predictions.csv` (70 dòng) và `summary.csv` trong `outputs/bt1/` hoặc `outputs/bt2/`. Mỗi bảng dự đoán có tên file, mã người nói, nhãn thật và dự đoán/Đúng–Sai của **tất cả** phương pháp; CSV dùng UTF-8 BOM để mở bằng Excel/pandas. Không in lại từng dòng CSV. Khi có WAV, xuất thêm `query_predictions.csv` và `query_details.json`; các file query cũ trong outputs là của lần nhận dạng trước, không được dùng cho báo cáo mặc định.

## Figures và notebook

SHOW_FIGURES=True dùng Matplotlib GUI và mở window thực sự; SAVE_FIGURES=True lưu PNG/SVG vào `outputs/bt1/figures/` hoặc `outputs/bt2/figures/`. Khi headless có thể đặt MPLBACKEND=Agg và dùng --no-figures. Mặc định một figure 2×2 gồm năm vector nguyên âm trên cùng đồ thị, accuracy Train/Test của tất cả phương pháp, confusion matrix Test tốt nhất theo đề và confusion matrix của phương án nhóm. Giữ highlight mọi nguyên âm đúng nhiều nhất và cặp nhầm nhiều nhất, kể cả đồng hạng. Khi có WAV mới mở thêm hình waveform, phân đoạn/1⁄3 giữa, Histogram và khoảng cách; `SHOW_INTERMEDIATE=True` hoặc `--intermediate` bổ sung spectrogram và FFT/MFCC từng bước. `SHOW_CV=True` mới có figure CV. Figures không ghi đè evidence.

- [BT1 notebook](notebooks/01_BT1_FFT_Vowel_Recognition.ipynb).
- [BT2 notebook](notebooks/02_BT2_MFCC_Vowel_Recognition.ipynb).

Mở bằng Jupyter hoặc VS Code và chọn kernel đã cài requirements. Cấu hình gần đầu notebook; Run All không tự train. Notebook exports vào outputs/notebooks. Mọi hình query lấy từ đúng inference object/model scope; five class mean vectors ghi rõ all-train.

## Dữ liệu và kết quả

Train/test được người dùng xác nhận giữ nguyên: 140 file/28 người train và 70 file/14 người test. Khác105 file/21 người mỗi tập ghi trong đề; không tự chia lại. Speaker folders và hashes không giao nhau. Method/scaler/centroids/calibration không fit trên test. Các kết quả official đã quan sát không còn được coi là untouched test cho nghiên cứu BT2 bổ sung.

Official tables,per-file predictions,confusion matrices và metrics lấy từ `experiments/bt1_bt2/final/official/`. Development OOF nằm ở final/oof; matched fixed-front controls được ghi scope riêng ở final/controls. Báo cáo `reports/bt1_bt2/FINALIZATION_REPORT.md` lấy số liệu từ artifacts, bao gồm việc original MFCC final thấp hơn baseline K4 trên test. Các báo cáo BT1–BT2 chỉ lưu local, không đưa lên Git.

## Đánh giá lại hoặc reproduce

Mặc định hai run scripts không retrain và không chạy lại toàn tập test. Lệnh official evaluation dùng đúng mô hình đã khóa, mặc định tái sử dụng kết quả tương thích:

```sh
PYTHONPATH=src python scripts/evaluate_vowels.py --authorized-official --split-confirmed
```

Chỉ thêm `--rerun` khi chủ động muốn tính lại bằng cùng model/data/spec; không dùng test để tuning. Công việc BT1–BT2 đã chốt, không còn bước nghiên cứu tiếp theo. Kiểm tra giao diện lệnh mà không train hoặc evaluation bằng `--help`.

Chỉ fit khi chủ động yêu cầu,output phải mới:

```sh
python scripts/train_vowels.py --method baseline_fft_512 --output /tmp/new_baseline.pkl
python scripts/train_vowels.py --method fft_utterance_l2 --output /tmp/new_fft_l2.pkl
python scripts/train_vowels.py --method baseline_mfcc_4 --output /tmp/new_mfcc_k4.pkl
python scripts/train_vowels.py --method mfcc_suppress_c0 --output /tmp/new_mfcc_hard_k2.pkl
```

Các lệnh trên fit lại đúng phương pháp được chỉ định, chỉ đọc train và từ chối ghi đè file mô hình đã tồn tại. Thay `--method` bằng `baseline_fft_1024`, `baseline_fft_2048` hoặc `baseline_mfcc_1` đến `baseline_mfcc_5` để tái lập các cấu hình theo đề. Có thể thêm `--fold 0` đến `--fold 4` để tái lập một lượt kiểm định chéo, với cấu hình phân đoạn tương ứng đã lưu. Không cần chạy các lệnh fit khi dùng notebook hoặc hai script trình bày.

## Cấu trúc và bằng chứng

Active configuration/model mapping: `configs/vowels/`. Checkpoints: `models/vowels/` và fold models trong final/oof. Production source: `src/xltn/vowels` và `src/xltn/presentation`. Evidence: `experiments/bt1_bt2/final`. Báo cáo nguồn số liệu và cleanup nằm local trong `reports/bt1_bt2/`.

Git lưu cấu hình, các mô hình BT1–BT2 hiện hành, notebook có output và kết quả đánh giá cần để mở bản bàn giao mà không huấn luyện lại. `outputs/`, môi trường Python, cache và các mảng nhiễu `.npz` lớn được bỏ qua; hình đầu ra được sinh lại khi chạy script/notebook. Để chạy lại đúng các thí nghiệm robustness lịch sử trong script nghiên cứu, cần giữ các mảng nhiễu local tại `experiments/bt1_bt2/final/noise/`; chúng không cần cho inference, bảng kết quả đã lưu hoặc notebook bàn giao. Các file theo dõi đóng góp cá nhân được giữ ngoài Git.

Mã nguồn chung, BT3–BT4, dữ liệu và tài liệu tham khảo trong `references/` được giữ. `preflight/` cung cấp các manifest và tập huấn luyện từ rời rạc. Thư mục `plan/`, công cụ tạo báo cáo/notebook, kiểm toán và khảo sát nội bộ chỉ lưu local, không cần khi chạy bài. BT2 đã chốt phương án K-means K4 theo đề và phương án cải tiến Hard K2; báo cáo nghiên cứu bổ sung lưu riêng ở local, không thay vào kết quả chính.

Hai notebook phân biệt cơ bản, nâng cao theo đề và cải tiến; BT1 không có thuật toán nâng cao riêng ngoài khảo sát NFFT bắt buộc. Công thức được đặt thành khối riêng, có giải thích ký hiệu. Bảng Train/CV/Test phân biệt kết quả chấm lại dữ liệu đã học với kiểm định chéo tách người nói và kiểm thử độc lập về người nói. Hai script tập trung vào bảng Train/Test và confusion matrix; dự đoán từng file nằm trong CSV. Nhận dạng WAV và hình phân tích đầu vào chỉ xuất hiện khi được yêu cầu. Runtime kiểm tra file, kích thước/nhãn mô hình, phạm vi train và dữ liệu hợp lệ; không dùng hash lịch sử làm điều kiện chặn chạy.


## Các thư mục chính

- `src/xltn/`: xử lý tín hiệu, trích xuất đặc trưng, mô hình và phần trình bày.
- `configs/vowels/`: cấu hình, registry checkpoint và tham số chạy BT1–BT2.
- `notebooks/`: cách thực hiện từng bước, hình minh họa và kết quả đã lưu.
- `Data/`, `preflight/manifests/`, `preflight/downloads/words/`: dữ liệu và danh sách file cần dùng.
- `models/vowels/`, `experiments/`: checkpoint và kết quả dùng bởi chương trình/notebook.
- `references/`, `docs/`: tài liệu tham khảo và yêu cầu bài tập.
- `scripts/`: lệnh huấn luyện và đánh giá tùy chọn.

Các file trong `plan/` và report cá nhân được giữ trên máy, không đưa vào Git. Khi tải repository, chạy chương trình và notebook theo hướng dẫn trên; không cần các công cụ dựng tài liệu hoặc kiểm toán nội bộ.
