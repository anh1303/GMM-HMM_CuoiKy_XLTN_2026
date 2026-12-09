# Cấu trúc BT1 và BT2

Hai bài dùng chung khâu đọc WAV, tìm vùng nguyên âm và trình bày kết quả; phần đặc trưng và mô hình được tách theo bài.

| Thành phần | Nơi sửa |
|---|---|
| Cấu hình chạy, WAV và tùy chọn hiển thị | `run_bt1.py`, `run_bt2.py`; mặc định chung trong `configs/vowels/run_defaults.json` |
| Notebook giải thích và minh họa | `notebooks/01_BT1_FFT_Vowel_Recognition.ipynb`, `notebooks/02_BT2_MFCC_Vowel_Recognition.ipynb` |
| Đọc cấu hình, nạp checkpoint, suy luận | `src/xltn/presentation/runtime.py` |
| Tổng hợp số liệu đã lưu | `src/xltn/presentation/overview.py` |
| Terminal, hình và tiện ích notebook | `src/xltn/presentation/terminal.py`, `plots.py`, `notebook_tools.py` |
| Histogram, đặc trưng và điều phối mô hình BT1–BT2 | `src/xltn/vowels/frontend.py` |
| FFT, phép biến đổi và so khớp BT1 | `src/xltn/bt1/` |
| MFCC, K-means và các cách so khớp BT2 | `src/xltn/bt2/` |
| DSP và tiện ích dùng chung với BT3–BT4 | `src/xltn/dsp.py`, `features.py`, `segmentation.py`, `common/` |

Luồng nhận dạng WAV: chương trình chạy hoặc notebook → `presentation/runtime.py` → `vowels/frontend.py` → mô hình BT1/BT2. Luồng tổng hợp Train/Test đọc dự đoán và metrics đã lưu, không cần huấn luyện hay đọc lại WAV.

## Cấu hình và bằng chứng

`delivery_registry.json` là nơi tra phương pháp, checkpoint, hash và kết quả kiểm thử/CV tương ứng. `dsp.json` quy định DSP; `histogram_frontend.json` quy định frontend. Không tạo thêm bản sao các cấu hình này trong notebook hoặc script.

| Dữ liệu | Đường dẫn từ gốc repository |
|---|---|
| Manifest và nhóm người nói | `preflight/manifests/train_vowels.csv`, `proposed_vowel_folds.csv` |
| Checkpoint học trên toàn bộ Train | `models/vowels/` |
| Kết quả huấn luyện, kiểm thử và CV | `experiments/bt1_bt2/final/training/`, `official/`, `oof/` |
| Hiệu chỉnh biên và đối chứng | `experiments/bt1_bt2/final/boundary/`, `controls/`, `development_prior/`, `robustness_oof/` |
| Nghiên cứu bổ sung BT2 | `experiments/bt2/targeted_refinement/` |
| So sánh Hard/K-means K2–5 đã chạy | `experiments/bt2/hard_vs_kmeans_k2_k5/`, `hard_vs_kmeans_test_k2_k5/` |
| CSV và hình có thể tạo lại | `outputs/bt1/`, `outputs/bt2/`, `outputs/notebooks/` |

Khi dọn thư mục, giữ checkpoint, dự đoán, manifest, calibration và provenance cùng nhau. Một số file pickle còn tham chiếu tên module Python cũ; kiểm tra khả năng nạp model trước khi đổi tên hoặc gộp module. Các module `model.py`, `advanced.py`, `strong.py` vẫn được frontend hoặc mô hình khác sử dụng.

## Bảo trì và kiểm tra

Sửa nội dung trình bày trực tiếp trong notebook và các module `presentation/`. Các script tạo notebook/report của đợt bàn giao cũ đã được bỏ vì nội dung mẫu không còn đồng bộ với notebook hiện tại.

Từ thư mục gốc, dùng môi trường BT1–BT3 đã thiết lập theo [README chính](../../README.md#bt1-đến-bt3).

```sh
python run_bt1.py --no-figures
python run_bt2.py --no-figures
```

Các lệnh trên đọc kết quả đã lưu. Bộ kiểm thử trình bày chạy bằng `python -m unittest discover -s tests/presentation -v`. Hai test trong `test_delivery.py` dùng đường dẫn tạm `/private/tmp` hiện có trên macOS. Hướng dẫn huấn luyện và đánh giá nằm trong [README của scripts](../../scripts/README.md).
