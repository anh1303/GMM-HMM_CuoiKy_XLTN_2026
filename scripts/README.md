# Utilities đang dùng

- `build_final_notebooks.py`: dựng notebook từ narrative/production helpers,không train.
- `notebook_presentation.py`: lời giải thích tiếng Việt, công thức riêng dòng và chú thích ký hiệu.
- `evaluate_training_vowels.py`: lưu kết quả chấm lại tập huấn luyện bằng checkpoint đã có, không fit thêm.
- `bt2_targeted_refinement.py`: provenance của nghiên cứu BT2 đã kết thúc; không nằm trên đường chạy trình bày.
- `verify_final_delivery.py`: fresh-kernel execution qua local IPC,lưu outputs.
- `evaluate_vowels.py`: evaluation explicit cho split official đã xác nhận,không fit/tune.
- `train_vowels.py`: reproduce một locked method vào checkpoint mới,train-only.
- `write_final_reports.py`: đọc saved results và cập nhật bộ report bàn giao.
- `finalize_cleanup.py`: cleanup allowlist một lần; không tạo archive.

Những script Phase01 giữ để teammate/Shared Core còn reproduce HMM pilots; không nằm trên đường chạy BT1/BT2. Trình diễn chỉ dùng hai root run scripts.
