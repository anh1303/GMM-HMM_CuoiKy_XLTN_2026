# Huấn luyện và đánh giá

Chạy từ thư mục gốc với môi trường BT1–BT3 và biến `PYTHONPATH=src` đã đặt theo [README chính](../README.md#cài-đặt-môi-trường).

```sh
python scripts/train_vowels.py --method baseline_fft_512 --output outputs/bt1/fft512.pkl
```

`train_vowels.py` học đúng cấu hình đã lưu từ dữ liệu train, yêu cầu output mới và không ghi đè checkpoint. Có thể dùng `--fold 0` đến `--fold 4` để học một lượt tách người nói.

Để đánh giá lại tập Test bằng checkpoint trong registry, dùng bản sao của repo trên macOS/Linux. Script đối chiếu đường dẫn với manifest dùng dấu `/` và ghi kết quả cùng metadata vào `experiments/bt1_bt2/final/` và `configs/vowels/`.

```sh
python scripts/evaluate_vowels.py --authorized-official --split-confirmed
```

Chỉ chạy lệnh sau khi xác nhận cách chia tập và được phép chấm Test. Script tái sử dụng kết quả tương thích theo mặc định. Thêm `--rerun` nếu cần chạy lại suy luận. Để xem kết quả đã lưu, dùng `run_bt1.py`, `run_bt2.py` hoặc notebook.

## Công cụ kiểm tra và tái lập BT1–BT2

Các script dưới đây dùng để kiểm tra và tái lập kết quả nghiên cứu đã lưu.

| Script | Mục đích |
|---|---|
| `evaluate_training_vowels.py` | Tạo kết quả suy luận trên Train từ checkpoint có sẵn |
| `bt2_targeted_refinement.py` | Tái lập đợt nghiên cứu BT2 có giới hạn |
| `bt2_compare_k.py` | So sánh Hard/K-means K2–5 trên các fold Train |
| `bt2_compare_k_test.py` | So sánh K2–5 trên Test khi chủ động yêu cầu đánh giá |

Xem [cấu trúc BT1–BT2](../configs/vowels/README.md) để tra luồng xử lý và vị trí kết quả.
