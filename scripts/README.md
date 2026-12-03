# Huấn luyện và đánh giá

Chạy từ thư mục gốc, sau khi cài `requirements.txt`:

```sh
python scripts/train_vowels.py --method baseline_fft_512 --output /tmp/fft512.pkl
PYTHONPATH=src python scripts/evaluate_vowels.py --authorized-official --split-confirmed
```

`train_vowels.py` học đúng cấu hình đã lưu từ dữ liệu train, yêu cầu output mới và không ghi đè checkpoint. Có thể dùng `--fold 0` đến `--fold 4` để học một lượt tách người nói.

`evaluate_vowels.py` đánh giá bằng checkpoint đã có, mặc định tái sử dụng kết quả tương thích; chỉ thêm `--rerun` khi chủ động muốn đánh giá lại. Hai lệnh này không cần cho cách chạy mặc định `run_bt1.py`, `run_bt2.py` hoặc mở notebook với kết quả đã lưu.
