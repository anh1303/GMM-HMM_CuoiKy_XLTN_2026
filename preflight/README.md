# Dữ liệu và manifest

Các file trong `manifests/` lưu danh sách WAV, nhãn, mã người nói và cách chia nhóm dùng bởi chương trình:

- `train_vowels.csv`, `proposed_vowel_folds.csv`: tập huấn luyện nguyên âm và các lượt tách người nói.
- `test_vowels_integrity.csv`: manifest của 70 WAV dùng để dự đoán và đánh giá BT3. BT1–BT2 tra tập Test qua `configs/vowels/delivery_registry.json`.
- `train_words.csv`, `proposed_word_folds.csv`, `word_labels.csv`: danh sách WAV, bảng chia fold và nhãn đã ghi cho bộ dữ liệu từ rời rạc.

`train_words.csv` tham chiếu WAV trong `downloads/words/train/`. Giữ các WAV tại vị trí này nếu dùng manifest. Khi huấn luyện, CLI BT4 nạp WAV và `TextLabels.docx` từ `Data/Dataset_NhanDangTuRoiRac/`, đồng thời dùng cách chia fold trong mã nguồn khớp với `proposed_word_folds.csv`. Các lệnh chạy có trong [hướng dẫn BT4](../configs/bt4/README.md).

Xem các lệnh nhận dạng và đánh giá trong [README chính](../README.md).
