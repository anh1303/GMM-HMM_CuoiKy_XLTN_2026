# BT2: so sánh trên tập TEST

Mô hình học từ 140 WAV / 28 người train; đánh giá trên 70 WAV / 14 người test. Không giao người nói hoặc nội dung WAV. K là số centroid cho mỗi nguyên âm. Giữ nguyên Histogram H1 và MFCC13 ở 1/3 giữa của pipeline đã bàn giao.

K-means theo đề: MFCC gốc, lấy khoảng cách từ trung bình frame tới centroid gần nhất. Hard: StandardScaler học trên train, đặt c0 = 0, rồi lấy trung bình khoảng cách bình phương từ từng frame tới centroid gần nhất. Cả hai đều dùng K-means để học centroid (random_state=42, n_init=10). Vì có khác biệt tiền xử lý, chênh lệch không chỉ do cách chấm điểm.

| K | Hard đúng / 70 | Hard accuracy | Hard Macro-F1 | K-means đúng / 70 | K-means accuracy | K-means Macro-F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 60 | 85.71% | 0.8559 | 62 | 88.57% | 0.8864 |
| 3 | 60 | 85.71% | 0.8546 | 61 | 87.14% | 0.8729 |
| 4 | 59 | 84.29% | 0.8409 | 64 | 91.43% | 0.9147 |
| 5 | 64 | 91.43% | 0.9142 | 63 | 90.00% | 0.8994 |

Mỗi phương pháp có predictions.csv, native_scores.csv, metrics.json và confusion_counts.csv. verification.json ghi nguồn/hash mô hình và kiểm tra kết quả cũ. Các K được chấm trên cùng một tập test; đây không phải các lần lặp ngẫu nhiên để tính SD. Không tự thay phương án mặc định dựa trên bảng test này.
