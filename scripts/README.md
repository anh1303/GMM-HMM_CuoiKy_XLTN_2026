# Huấn luyện và đánh giá

Chạy từ thư mục gốc, sau khi cài `requirements.txt`:

```sh
python scripts/train_vowels.py --method baseline_fft_512 --output /tmp/fft512.pkl
PYTHONPATH=src python scripts/evaluate_vowels.py --authorized-official --split-confirmed
```

`train_vowels.py` học đúng cấu hình đã lưu từ dữ liệu train, yêu cầu output mới và không ghi đè checkpoint. Có thể dùng `--fold 0` đến `--fold 4` để học một lượt tách người nói.

`evaluate_vowels.py` đánh giá bằng checkpoint đã có, mặc định tái sử dụng kết quả tương thích; chỉ thêm `--rerun` khi chủ động muốn đánh giá lại. Hai lệnh này không cần cho cách chạy mặc định `run_bt1.py`, `run_bt2.py` hoặc mở notebook với kết quả đã lưu.

## Công cụ kiểm tra và tái lập BT1–BT2

Các script nghiên cứu và đánh giá Train bên dưới được bàn giao cùng source để reviewer kiểm tra các kết quả đã lưu; chúng không cần cho chương trình trình bày. `verify_final_delivery.py` là công cụ local tùy chọn, không nằm trong bộ source công khai.

| Script | Mục đích |
|---|---|
| `evaluate_training_vowels.py` | Tạo kết quả suy luận trên Train từ checkpoint có sẵn |
| `bt2_targeted_refinement.py` | Tái lập đợt nghiên cứu BT2 có giới hạn |
| `bt2_compare_k.py` | So sánh Hard/K-means K2–5 trên các fold Train |
| `bt2_compare_k_test.py` | So sánh K2–5 trên Test khi chủ động yêu cầu đánh giá |
| `verify_final_delivery.py` | Chạy notebook trong kernel mới và ghi lại outputs |

Không chạy lại các script nghiên cứu chỉ để đổi lời giải thích hoặc hình thức trình bày. Sửa notebook hiện tại trực tiếp; các bộ sinh notebook/report và script cleanup của đợt bàn giao cũ đã được dọn.

Xem [cấu trúc BT1–BT2](../configs/vowels/README.md) để tra luồng xử lý và vị trí bằng chứng. Các script `phase01_*`, `run_phase01.py`, `build_phase01_report.py`, `verify_phase01.py` thuộc phần DSP/HMM dùng chung nên giữ riêng với phạm vi BT1–BT2.
