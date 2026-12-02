# XLTN cuối kỳ — Nhận dạng nguyên âm

Hai entrypoints trình diễn duy nhất:

```sh
python run_bt1.py
python run_bt2.py
```

## Cài môi trường

Python≥3.11. Tạo môi trường và cài dependencies:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Môi trường sẵn trên máy này: `preflight/.venv/bin/python`. Chạy từ repository root. Source,notebook và run scripts dùng chung engine `xltn.presentation.runtime` và numerical module `xltn.vowels.frontend`.

## Cấu hình chạy

Sửa phần đầu `run_bt1.py`/`run_bt2.py`: AUDIO_PATH,N_FFT hoặc K,GAIN,ADD_NOISE,SNR_DB,NOISE_SEED,TRUE_LABEL,MODE,RESULT_SET,SHOW_FIGURES,SHOW_INTERMEDIATE,SHOW_ALL_FILES,SAVE_FIGURES. NFFT/K chỉ thay baseline; final BT1 vẫn FFT512,final BT2 original vẫn Hard K2+c0 suppression. None kế thừa defaults; False và1.0 là override hợp lệ.

- AUDIO_PATH=None chọn gained example thật; nếu không có thì chọn mẫu hợp lệ.
- WAV thuộc train dùng đúng held-out speaker-fold model; test hoặc WAV ngoài manifest dùng all-train checkpoints.
- WAV ngoài manifest không suy nhãn từ tên file. TRUE_LABEL=None thì chỉ báo prediction/scores,không accuracy của WAV đó.
- GAIN/noise thực sự áp dụng rồi chạy lại segmentation/features; không giả dùng saved clean prediction.
- RESULT_SET="official" mặc định đọc saved official results; "development" đọc grouped OOF. Bảng toàn tập không được mô tả là vừa inference lại toàn bộ khi chỉ đọc saved artifacts.

CLI thuận tiện:

```sh
python run_bt1.py --parameter 1024 --gain 0.5 --no-figures
python run_bt2.py --parameter 2 --noise --snr 10 --seed 42
python run_bt1.py --audio /path/to/new.wav --truth a
python run_bt2.py --results development --no-all-files
```

## Figures và notebook

SHOW_FIGURES=True dùng Matplotlib GUI và mở window thực sự; SAVE_FIGURES=True lưu PNG/SVG vào `outputs/bt1/figures/` hoặc `outputs/bt2/figures/`. Khi headless có thể đặt MPLBACKEND=Agg và dùng --no-figures. Figures không ghi vào immutable evidence.

- [BT1 notebook](notebooks/01_BT1_FFT_Vowel_Recognition.ipynb).
- [BT2 notebook](notebooks/02_BT2_MFCC_Vowel_Recognition.ipynb).

Mở bằng Jupyter hoặc VS Code và chọn kernel đã cài requirements. Cấu hình gần đầu notebook; Run All không tự train. Notebook exports vào outputs/notebooks. Mọi hình query lấy từ đúng inference object/model scope; five class mean vectors ghi rõ all-train.

## Dữ liệu và kết quả

Train/test được người dùng xác nhận giữ nguyên:140 file/28 người train và70 file/14 người test. Khác105 file/21 người mỗi tập ghi trong đề; không tự chia lại. Speaker folders và hashes không giao nhau. Method/scaler/centroids/calibration không fit trên test. Các kết quả official đã quan sát không còn được coi là untouched test cho nghiên cứu BT2 bổ sung.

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

Active configuration/model mapping: `configs/final/`. Checkpoints: `models/vowels/` và fold models trong final/oof. Production source: `src/xltn/vowels` và `src/xltn/presentation`. Evidence: `experiments/bt1_bt2/final`. Báo cáo nguồn số liệu và cleanup nằm local trong `reports/bt1_bt2/`.

Git lưu cấu hình, các mô hình BT1–BT2 hiện hành, notebook có output và kết quả đánh giá cần để mở bản bàn giao mà không huấn luyện lại. `outputs/`, môi trường Python, cache và các mảng nhiễu `.npz` lớn được bỏ qua; hình đầu ra được sinh lại khi chạy script/notebook. Để chạy lại đúng các thí nghiệm robustness lịch sử trong script nghiên cứu, cần giữ các mảng nhiễu local tại `experiments/bt1_bt2/final/noise/`; chúng không cần cho inference, bảng kết quả đã lưu hoặc notebook bàn giao. Các file theo dõi đóng góp cá nhân được giữ ngoài Git.

Không còn demo directory hoặc archive BT1–BT2. Shared Core,BT3–BT4,preflight,dataset và reference documents được giữ. BT2 đã chốt phương án K-means K4 theo đề và phương án cải tiến Hard K2; báo cáo nghiên cứu bổ sung lưu riêng ở local, không thay vào kết quả chính.

Hai notebook phân biệt cơ bản, nâng cao theo đề và cải tiến; BT1 không có thuật toán nâng cao riêng ngoài khảo sát NFFT bắt buộc. Công thức được đặt thành khối riêng, có giải thích ký hiệu. Bảng Train/CV/Test phân biệt kết quả chấm lại dữ liệu đã học với kiểm định chéo tách người nói và kiểm thử độc lập về người nói. Hai script hiển thị bảng so sánh, kết quả từng file, confusion matrix, recall và nhận dạng WAV mới; hình được gộp thành một cửa sổ sáu ô cho mỗi bài.
