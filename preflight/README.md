# Dữ liệu và manifest

Các file trong `manifests/` lưu danh sách WAV, nhãn, mã người nói và cách chia nhóm dùng bởi chương trình:

- `train_vowels.csv`, `proposed_vowel_folds.csv`: tập huấn luyện nguyên âm và các lượt tách người nói.
- `test_vowels_integrity.csv`: thông tin tập kiểm thử nguyên âm được cấp ban đầu; BT1–BT2 đọc tập test đã xác nhận qua registry trong `configs/vowels/`.
- `train_words.csv`, `proposed_word_folds.csv`, `word_labels.csv`: dữ liệu từ rời rạc và nhãn dùng cho BT4.

`downloads/words/train/` chứa WAV huấn luyện từ rời rạc; `downloads/words/TextLabels.docx` là bảng nhãn. Giữ nguyên đường dẫn tương đối trong manifest để các chương trình đọc cùng dữ liệu.

Để chạy BT1–BT2, xem hướng dẫn tại [README](../README.md). Các công cụ kiểm toán và tài liệu làm việc local không cần cho việc mở notebook hoặc nhận dạng WAV.
