# BT2: Hard và K-means, K = 2–5

Kiểm định chéo 5 fold tách người nói, 140 WAV / 28 người thuộc train. Không đọc WAV official test. Mỗi K là số centroid cho từng nguyên âm. Dùng MFCC13, Histogram H1, vùng 1/3 giữa và cấu hình phân đoạn đã hiệu chỉnh riêng từng fold.

Hard: StandardScaler học trên train của fold, đặt c0 = 0, sau đó tính trung bình khoảng cách bình phương từ từng frame tới centroid gần nhất. K-means theo đề: MFCC gốc, khoảng cách từ vector trung bình câu tới centroid gần nhất. Cả hai đều huấn luyện centroid bằng K-means. matched_mean là đối chứng giữ nguyên scaler, bỏ c0 và centroid của Hard, chỉ đổi cách chấm điểm.

| Phương pháp | K | Đúng / 140 | Accuracy | Macro-F1 | Accuracy fold trung bình ± SD mẫu |
|---|---:|---:|---:|---:|---:|
| kmeans | 2 | 111 | 79.29% | 0.7893 | 79.47 ± 5.61% |
| hard | 2 | 128 | 91.43% | 0.9130 | 91.20 ± 4.70% |
| matched_mean | 2 | 129 | 92.14% | 0.9202 | 92.00 ± 3.30% |
| kmeans | 3 | 110 | 78.57% | 0.7835 | 78.80 ± 5.72% |
| hard | 3 | 127 | 90.71% | 0.9076 | 90.67 ± 3.92% |
| matched_mean | 3 | 127 | 90.71% | 0.9076 | 90.67 ± 3.92% |
| kmeans | 4 | 112 | 80.00% | 0.7988 | 80.40 ± 7.10% |
| hard | 4 | 128 | 91.43% | 0.9137 | 91.33 ± 5.19% |
| matched_mean | 4 | 126 | 90.00% | 0.8996 | 89.87 ± 6.92% |
| kmeans | 5 | 117 | 83.57% | 0.8352 | 83.87 ± 5.44% |
| hard | 5 | 124 | 88.57% | 0.8849 | 88.13 ± 7.53% |
| matched_mean | 5 | 122 | 87.14% | 0.8720 | 86.53 ± 11.12% |

Trong lượt so sánh này, Hard K2 và K4 cùng đúng 128/140 (91,43%). Hard K2 dùng ít centroid hơn, SD giữa fold thấp hơn và vẫn là lựa chọn hợp lý để giữ. K-means theo đề tốt nhất ở K5: 117/140 (83,57%). Tăng K không bảo đảm tăng accuracy. Với đối chứng matched_mean, Hard K2 kém 1 mẫu, K3 bằng nhau, K4 và K5 hơn 2 mẫu; do đó không thể quy toàn bộ chênh lệch với baseline cho cách chấm điểm Hard.

Accuracy toàn bộ gộp 140 mẫu khác trung bình accuracy của các fold vì kích thước fold là 30/30/30/25/25. SD mô tả biến thiên giữa fold, không phải khoảng tin cậy. Đây là so sánh development, chưa chứng minh khác biệt có ý nghĩa thống kê hoặc khả năng tổng quát hóa trên dữ liệu mới.

Dự đoán từng file, confusion matrix và metrics nằm trong thư mục từng phương pháp; summary.csv tổng hợp kết quả, paired_changes.csv ghi số mẫu Hard sửa đúng/làm sai so với từng đối chứng. verification.json ghi nguồn mô hình, hash và kiểm tra parity với pipeline hiện hành.
