# Bằng chứng BT3 · 07/12/2026

[Notebook thi](../../notebooks/03_BT3_MFCC_HMM_Vowel_Recognition.ipynb) · [Lệnh chạy](README.md) · [Phản hồi từng yêu cầu](../../docs/Phan_hoi_tung_yeu_cau_BT1_BT4.docx)

| Nội dung | Bằng chứng gốc |
|---|---|
| Dữ liệu và chia fold | [140 Train](../../preflight/manifests/train_vowels.csv), [70 Test](../../preflight/manifests/test_vowels_integrity.csv), [5 fold](../../preflight/manifests/proposed_vowel_folds.csv). Mỗi dòng WAV có SHA-256 trong manifest tương ứng. |
| CV trên Train | [Bảng 27 cấu hình và heatmap](../../experiments/bt3/semi_tied_full/cv), [quyết định trước Test](../../experiments/bt3/semi_tied_full/cv/selection.json). Từng thư mục cấu hình có dự đoán ngoài fold, so sánh ghép cặp với mô hình đường chéo và phép biến đổi của từng fold. |
| Chọn bản demo | [Yêu cầu đánh giá bổ sung](../../experiments/bt3/semi_tied_full/additional/D26_S3_M3/config/requested.json), [checkpoint dùng trong thi](../../models/bt3/semi_tied_D26_S3_M3.pkl). 26/4/1 thắng theo quy tắc CV; 26/3/3 đồng hạng accuracy, được chọn tạm sau so sánh trên Test. |
| Refit | [Lịch sử EM, hình theo nguyên âm và phép thích nghi](../../experiments/bt3/semi_tied_full/additional/D26_S3_M3/fit). Checkpoint lưu ID của 140 WAV, scaler, DSP, nhãn, cấu hình, năm HMM, phép biến đổi chung và điều kiện kết thúc. |
| Test | [Dự đoán từng file](../../experiments/bt3/semi_tied_full/additional/D26_S3_M3/test_predictions/predictions.csv), [accuracy và confusion](../../experiments/bt3/semi_tied_full/additional/D26_S3_M3/test_evaluation), [năm đường Viterbi](../../experiments/bt3/semi_tied_full/additional/D26_S3_M3/viterbi_test5). 69/70, lỗi test_0016 (/a/ → /o/). |
| Đối chứng vùng cắt | [So sánh cặp trên Train](../../experiments/bt3/crop_comparison/summary.csv), [nguồn đối chứng](../../experiments/bt3/crop_comparison/provenance.json). Lượt đường chéo occupancy_warning. |
| Kiểm tra toàn bộ | [SHA-256 tại thời điểm đóng gói](evidence_hashes.json), [chương trình xác minh](../../scripts/verify_bt3_delivery.py). Chạy với Python thông thường, giữ bật câu lệnh assert. |

[Provenance của CV đường chéo đầu vào](../../experiments/bt3/c0_vtlp/cv/provenance.json) ghi phiên bản thư viện, hash mã và manifest khi chạy. Lượt semi-tied lưu thư mục nguồn trong selection, cùng transform và objective từng fold. Checkpoint refit không nhúng Git SHA, hash của từng checkpoint đường chéo đầu vào hay bản ghi môi trường riêng. Hash bàn giao được tính ngày 07/12 sau khi khôi phục tệp.
