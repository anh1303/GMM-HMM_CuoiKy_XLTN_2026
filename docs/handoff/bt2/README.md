# BT2 Targeted Refinement Report

Quyết định cuối theo yêu cầu người dùng: **giữ Raw MFCC13 Mean K4 (nâng cao theo đề) và StandardScaler → Suppress c0 → Hard Frame-wise K2 (cải tiến đã khóa)**. Rút recommendation Mean K2 khỏi phương án bàn giao. Không sửa phương pháp từ kết quả test và không mở thêm nghiên cứu.

## 1. Correctness và đối chiếu đề DOCX

Đã đọc trực tiếp `docs/K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx`; SHA256 `b29aa0ff14af607555541b5f20b287b3887d0968316ab5b689a399ca3d5c4081`. BT2 cơ bản yêu cầu MFCC13, lấy 1/3 giữa, trung bình frame → người nói → lớp và Euclidean. Phần nâng cao trong đề nêu rõ K-means K=2,3,4,5, fit trên **tất cả stable MFCC frames từng nguyên âm**, so mean-query với 5×K centroid, rồi báo cáo bảng K và confusion matrix trường hợp tốt nhất.

Do đó K4 không phải baseline bị thêm cải tiến ngoài đề. Cần phân biệt **cơ bản K1**, **nâng cao theo đề K2–5**, và **cải tiến của nhóm**. K4 dùng MFCC thô, giữ c0, không scaler, không trọng số, không Hard Matching; checkpoint có shape (5,4,13). Seed42, n_init10, max_iter300 là tham số triển khai đã khai báo; không tìm seed trên test.

Stage A PASS: train/scaler IDs đúng toàn bộ 140 file; scaler mean/std đối chiếu lại từ 1.409 train frames có sai số tối đa bằng0; c0 bị đặt0 sau scaler ở cả clustering và inference. Label order a/e/i/o/u, hard score là âm của trung bình khoảng cách bình phương tới centroid gần nhất trong từng lớp. Native scores, file IDs, prediction argmax và mẫu số khớp kết quả lưu. Không phát hiện mismatch model/feature/evaluation.

Dataset giữ nguyên: train140/28 người, test70/14 người, không trùng người nói hoặc SHA nội dung. Đề mô tả105/21 mỗi tập; không chia lại để khớp mô tả. Stage A/B chỉ đọc aggregate/saved test results; không dùng lỗi từng file test để thiết kế ứng viên.

## 2. Original official evaluation

| Phương pháp | Accuracy | Macro-F1 | Recall a/e/i/o/u |
| --- | --- | --- | --- |
| baseline_mfcc_1 | 55/70 (78.57%) | 0.7837 | a:85.7%, e:85.7%, i:78.6%, o:57.1%, u:85.7% |
| baseline_mfcc_2 | 62/70 (88.57%) | 0.8864 | a:78.6%, e:92.9%, i:100.0%, o:85.7%, u:85.7% |
| baseline_mfcc_3 | 61/70 (87.14%) | 0.8729 | a:85.7%, e:85.7%, i:92.9%, o:71.4%, u:100.0% |
| baseline_mfcc_4 | 64/70 (91.43%) | 0.9147 | a:85.7%, e:85.7%, i:100.0%, o:92.9%, u:92.9% |
| baseline_mfcc_5 | 63/70 (90.00%) | 0.8994 | a:71.4%, e:85.7%, i:100.0%, o:92.9%, u:100.0% |
| mfcc_suppress_c0 | 60/70 (85.71%) | 0.8559 | a:78.6%, e:71.4%, i:85.7%, o:92.9%, u:100.0% |

Gained/lost của Hard K2 so Mean K2:6/8; so Mean K4:3/7. Đây là mô tả kết quả ban đầu, không là đầu vào chọn candidate. Confusion matrices đầy đủ giữ trong official artifacts; hàng thật, cột dự đoán a/e/i/o/u, không có technical failure.

**baseline_mfcc_4**

| Thật / dự đoán | a | e | i | o | u |
| --- | --- | --- | --- | --- | --- |
| a | 12 | 1 | 0 | 1 | 0 |
| e | 2 | 12 | 0 | 0 | 0 |
| i | 0 | 0 | 14 | 0 | 0 |
| o | 1 | 0 | 0 | 13 | 0 |
| u | 0 | 0 | 1 | 0 | 13 |

**mfcc_suppress_c0**

| Thật / dự đoán | a | e | i | o | u |
| --- | --- | --- | --- | --- | --- |
| a | 11 | 2 | 0 | 1 | 0 |
| e | 3 | 10 | 0 | 1 | 0 |
| i | 0 | 0 | 12 | 0 | 2 |
| o | 0 | 1 | 0 | 13 | 0 |
| u | 0 | 0 | 0 | 0 | 14 |

## 3. Existing evidence và protocol

Đã tái sử dụng40 cấu hình Histogram development từ `stageB_existing_evidence.json` và `existing_evidence.csv`: Raw Mean K1–5; StandardScaler Mean/Hard K2–5; c0 controls; soft matching; RobustScaler. Bảng CSV giữ scope, fold correct, Macro-F1, fold variability, K/scaler/c0/matching và kích thước model. Recall/confusion theo fold nằm trong JSON. Ba scope **initial Histogram**, **fixed σ3**, **fold-local calibration** được giữ riêng; không ghép chúng thành matched comparisons.

Core candidates và stopping rule được khóa trước fit tại `protocol.json`: raw Mean K2–5 tái sử dụng; scaled Mean/Hard K2–5 dùng đúng cùng scaler/centroid trong mỗi K; c0 Mean/Hard K2 và K4 dùng đúng cùng centroid trong từng c0 policy. Frontend, middle-third và MFCC conventions không đổi. Không mở soft/RobustScaler/partial weights mới vì đối chứng chính đã đủ để đánh giá quyết định.

## 4. Matched development results

| Cấu hình | Đúng/N | Macro-F1 | Accuracy fold mean ± sample SD | Đúng theo fold0…4 |
| --- | --- | --- | --- | --- |
| raw_mean_K2 | 111/140 (79.29%) | 0.7893 | 79.47 ± 5.61% | 21, 24, 25, 20, 21 |
| raw_mean_K3 | 110/140 (78.57%) | 0.7835 | 78.80 ± 5.72% | 21, 23, 25, 20, 21 |
| raw_mean_K4 | 112/140 (80.00%) | 0.7988 | 80.40 ± 7.10% | 23, 21, 25, 21, 22 |
| raw_mean_K5 | 117/140 (83.57%) | 0.8352 | 83.87 ± 5.44% | 25, 23, 25, 23, 21 |
| scaled_mean_K2 | 125/140 (89.29%) | 0.8907 | 88.80 ± 6.79% | 28, 29, 27, 21, 20 |
| scaled_hard_K2 | 126/140 (90.00%) | 0.8974 | 89.47 ± 7.47% | 29, 29, 27, 21, 20 |
| scaled_mean_K3 | 122/140 (87.14%) | 0.8712 | 87.07 ± 3.22% | 25, 27, 27, 21, 22 |
| scaled_hard_K3 | 124/140 (88.57%) | 0.8849 | 88.53 ± 1.45% | 26, 27, 27, 22, 22 |
| scaled_mean_K4 | 125/140 (89.29%) | 0.8924 | 88.80 ± 9.70% | 27, 28, 29, 18, 23 |
| scaled_hard_K4 | 129/140 (92.14%) | 0.9208 | 91.87 ± 4.72% | 28, 28, 29, 21, 23 |
| scaled_mean_K5 | 122/140 (87.14%) | 0.8707 | 86.93 ± 5.59% | 25, 29, 26, 21, 21 |
| scaled_hard_K5 | 123/140 (87.86%) | 0.8781 | 87.73 ± 5.35% | 25, 29, 26, 22, 21 |
| c0_mean_K2 | 129/140 (92.14%) | 0.9202 | 92.00 ± 3.30% | 27, 28, 29, 23, 22 |
| c0_hard_K2 | 128/140 (91.43%) | 0.9130 | 91.20 ± 4.70% | 27, 28, 29, 23, 21 |
| c0_mean_K4 | 126/140 (90.00%) | 0.8996 | 89.87 ± 6.92% | 26, 29, 27, 20, 24 |
| c0_hard_K4 | 128/140 (91.43%) | 0.9137 | 91.33 ± 5.19% | 27, 29, 27, 21, 24 |

Fold sizes30/30/30/25/25; pooled accuracy và mean fold accuracy khác trọng số. Histogram calibration chỉ dùng training labels từng fold; fold0 σ2, các fold còn lại σ3. Nhãn biên do agent đánh từ tín hiệu, được cho phép dùng, không phải ground truth nghe độc lập.

| Thành phần | Trước | Sau | Gained | Lost | Δ điểm % |
| --- | --- | --- | --- | --- | --- |
| Scaling K2 | raw_mean_K2 | scaled_mean_K2 | 21 | 7 | +10.00 |
| Scaling K4 | raw_mean_K4 | scaled_mean_K4 | 20 | 7 | +9.29 |
| Matching K2 | scaled_mean_K2 | scaled_hard_K2 | 1 | 0 | +0.71 |
| Matching K4 | scaled_mean_K4 | scaled_hard_K4 | 4 | 0 | +2.86 |
| c0 tại Hard K2 | scaled_hard_K2 | c0_hard_K2 | 7 | 5 | +1.43 |
| c0 tại Hard K4 | scaled_hard_K4 | c0_hard_K4 | 5 | 6 | -0.71 |
| Matching sau bỏ c0 K2 | c0_mean_K2 | c0_hard_K2 | 0 | 1 | -0.71 |
| Capacity Hard bỏ c0 | c0_hard_K2 | c0_hard_K4 | 5 | 5 | +0.00 |

Hard K2 với c0 giữ lại chỉ hơn Mean K2 một file ở fold0; sau bỏ c0, Hard K2 kém Mean K2 một file ở fold4. c0 giúp K2 nhưng không đồng nhất ở K4; K4 Hard giữ c0 đạt129/140 còn bỏ c0 đạt128/140. Không thể quy toàn bộ gain của composite cho Hard Matching hoặc coi lựa chọn c0+Hard K2 nhất quán mọi fold.

## 5. Bounded nested selection

Outer dùng5 speaker folds cũ; inner GroupKFold3 shuffle seed42. Bốn family scaled_mean/scaled_hard K2–5 và c0_mean/c0_hard K2,K4 được khóa trước. Quy tắc: trong1 file đúng so với maximum inner, chọn K nhỏ hơn. Scaler/centroid và calibration chỉ dùng inner-train. Không refit outer khi checkpoint tương thích đã có.

| Family | Outer score | Macro-F1 | K được chọn ở outer0…4 |
| --- | --- | --- | --- |
| scaled_mean | 126/140 (90.00%) | 0.8995 | 2, 4, 2, 3, 3 |
| scaled_hard | 128/140 (91.43%) | 0.9134 | 2, 4, 2, 3, 3 |
| c0_mean | 128/140 (91.43%) | 0.9137 | 2, 4, 4, 2, 2 |
| c0_hard | 127/140 (90.71%) | 0.9065 | 4, 4, 4, 2, 2 |

K không ổn định hoàn toàn giữa các outer folds. c0 Mean và scaled Hard cùng128/140; đây là kiểm tra độ ổn định hữu hạn trên development đã được nghiên cứu, không phải independent validation hay đảm bảo phương án mới tốt hơn test.

## 6. Robustness và độ phức tạp

| Phương pháp | Điều kiện | Accuracy mean ± sample SD | Realizations |
| --- | --- | --- | --- |
| c0_hard_K2 | AWGN 20dB | 87.43 ± 0.64% | 5 |
| c0_hard_K2 | AWGN 10dB | 67.43 ± 0.96% | 5 |
| c0_hard_K2 | AWGN 0dB | 54.14 ± 0.93% | 5 |
| c0_hard_K2 | gain 0.5 | 91.43% | 1 |
| c0_hard_K2 | gain 2.0 | 91.43% | 1 |
| c0_mean_K2 | AWGN 20dB | 87.57 ± 0.39% | 5 |
| c0_mean_K2 | AWGN 10dB | 67.29 ± 0.93% | 5 |
| c0_mean_K2 | AWGN 0dB | 54.57 ± 0.64% | 5 |
| c0_mean_K2 | gain 0.5 | 92.14% | 1 |
| c0_mean_K2 | gain 2.0 | 92.14% | 1 |
| scaled_hard_K4 | AWGN 20dB | 79.00 ± 0.81% | 5 |
| scaled_hard_K4 | AWGN 10dB | 58.00 ± 0.93% | 5 |
| scaled_hard_K4 | AWGN 0dB | 51.29 ± 0.32% | 5 |
| scaled_hard_K4 | gain 0.5 | 87.14% | 1 |
| scaled_hard_K4 | gain 2.0 | 90.00% | 1 |

Noise realizations gồm original và seeds101/202/303/404, dùng nguyên noise arrays/power-reference đã khóa. Năm lần nhiễu trên cùng dataset không phải năm dataset độc lập. Model fit clean train, không fit trên corruption. c0 Mean K2 giữ129/140 ở cả gain0.5 và2; scaled Hard K4 giảm122/140 và126/140.

| Phương pháp | Centroid scalars | Matching trên T frames | Fit mới do đổi scoring |
| --- | --- | --- | --- |
| Mean K2 | 130 | O(T×13 + 5×2×13) | 0 |
| Hard K2 | 130 | O(T×5×2×13) | 0 |
| Hard K4 | 260 | O(T×5×4×13) | 0 |

Scaler thêm mean/scale13 chiều; centroid và scaler của Mean/Hard cùng policy/K giống hệt nhau. Không refit chỉ vì đổi scoring. Model sizes cụ thể ở `clean_summary.json`; timing lần chạy không được coi benchmark latency.

## 7. Recommendation trước test và lượt test bổ sung được cho phép

Trước khi đọc lại audio test, đã khóa **c0 Mean K2**: clean129/140, fold SD3.30 điểm%, đơn giản hơn Hard, robustness tốt hơn retained-c0 Hard K4 cùng129/140. Đây là chênh lệch nhỏ: so incumbent chỉ sửa đúng1 file, không phải bằng chứng thắng chắc. Specification timestamp/hash nằm trong `recommendation/spec.json`; checkpoint wrapper dùng lại chính xác all-train scaler/centroids của Hard K2 và adapter mean-query tường minh. Không fit lại learned geometry tương thích.

Người dùng sau đó cho phép “tiến hành thử trên test”. Chỉ một candidate đã khóa được đánh giá; không chạy các candidate khác, không tuning sau kết quả. **Revised post-evaluation Mean K2: 59/70 (84.29%), Macro-F1 0.8427.** Không gọi đây là independent blind test vì official results đã được quan sát trước nghiên cứu.

| So Mean K2 mới với | Gained | Lost |
| --- | --- | --- |
| baseline_mfcc_1 | 12 | 8 |
| baseline_mfcc_2 | 6 | 9 |
| baseline_mfcc_4 | 3 | 8 |
| mfcc_suppress_c0 | 0 | 1 |

Kết quả59/70 thấp hơn incumbent60/70 và Mean K4 64/70. Người dùng yêu cầu rút Mean K2 và giữ K4 + Hard K2; không promote candidate vào registry/notebook/run. Giữ toàn bộ original official artifacts nguyên SHA, kết quả revised nằm riêng. Không sửa immutable spec cũ thành phương pháp khác.

## 8. So sánh Train/CV/Test trong bàn giao

| Mức | Phương pháp | Train đúng/N | CV đúng/N | Test đúng/N | Train % | CV % | Test % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cơ bản | MFCC Mean K1 | 107/140 | 105/140 | 55/70 | 76.43 | 75.00 | 78.57 |
| Nâng cao theo đề | MFCC Mean K2 | 120/140 | 111/140 | 62/70 | 85.71 | 79.29 | 88.57 |
| Nâng cao theo đề | MFCC Mean K3 | 123/140 | 110/140 | 61/70 | 87.86 | 78.57 | 87.14 |
| Nâng cao theo đề | MFCC Mean K4 | 132/140 | 112/140 | 64/70 | 94.29 | 80.00 | 91.43 |
| Nâng cao theo đề | MFCC Mean K5 | 132/140 | 117/140 | 63/70 | 94.29 | 83.57 | 90.00 |
| Cải tiến của nhóm | MFCC · Scale + bỏ c0 + Hard K2 | 135/140 | 128/140 | 60/70 | 96.43 | 91.43 | 85.71 |

Train là resubstitution trên dữ liệu đã fit; CV là held-out speaker-fold predictions; test là70 file riêng. Hard K2 tốt hơn trên Train/CV nhưng thấp hơn K4 trên test. Giữ c0 có thể giữ thông tin phân biệt bên cạnh nuisance gain; scaling/matching cũng thay đổi geometry và tổng hợp frame. Đây là giả thuyết, không kết luận nhân quả từ test; khác biệt người nói và test nhỏ có thể làm thứ hạng thay đổi.

## 9. Số cấu hình, fits và stopping decision

Tái sử dụng40 saved development configurations. Core mở5 learned configurations cần bổ sung fold-local evidence: scaled K2–5 và c0 K4, trong giới hạn12. Chỉ9 outer-fold fits mới (4 fold0 scaled +5 c0 K4); Mean/Hard không tính là hai learned geometries. Nested dùng90 inner fits =5 outer×3 inner×6 geometries,0 outer refit. **Tổng99 fit calls mới;0 all-train refit,0 test fit.** Training resubstitution chỉ inference140 file với10 checkpoint đã có, không thêm mô hình.

Kết thúc lượt nghiên cứu. Phương án bàn giao: Raw MFCC Mean K4 và c0 Hard K2; BT1 giữ Raw FFT và Utterance/Class L2. Các thay đổi tiếp theo chỉ phục vụ trình bày theo yêu cầu: notebook phân cấp, bảng Train/CV/Test, terminal tiếng Việt, một cửa sổ6 hình cần thiết. Không thêm research phase, không push, không archive.

Provenance: `scripts/bt2_targeted_refinement.py`, `stageA_audit.json`, `stageB_existing_evidence.json`, `protocol.json`, `clean_summary.json`, `fit_events.json`, `nested/protocol.json`, `nested/outer*.json`, `nested/summary.json`, `robustness_summary.json`, `recommendation/*`, `revised_official/c0_mean_K2/*`; all under `experiments/bt2/targeted_refinement/`. Training descriptive results: `experiments/bt1_bt2/final/training/`, generated by `scripts/evaluate_training_vowels.py`.
