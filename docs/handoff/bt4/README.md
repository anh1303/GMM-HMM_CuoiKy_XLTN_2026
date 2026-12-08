# Handoff review BT4

> **Cập nhật rà soát 08/12/2026:** Các mục BT4-01, BT4-02, BT4-03, BT4-04 và BT4-06 đã được xử lý và kiểm chứng (còn BT4-05 chờ tập Test thi). Xem chi tiết tại [`configs/bt4/README_BT4_UPDATE.md`](../../../configs/bt4/README_BT4_UPDATE.md).

**Xác nhận dữ liệu ngày 06/12/2026:** giảng viên đã xác nhận split nguyên âm hiện tại **140 Train / 70 Test là đúng**. Đây không phải sai lệch cần xử lý hay điều kiện chờ nghiệm thu. Đề gốc vẫn được giữ nguyên văn 105/105; số liệu kết quả báo cáo dùng split thực tế đã xác nhận.

Ngày review: 06/12/2026. Phạm vi: source, model đã lưu, số liệu CV/Train và yêu cầu Bài 4 kế thừa Bài 3. **Không sửa lỗi trong lượt này** theo chỉ dẫn người dùng. Không refit, không chạy lại grid, không chấm lại toàn bộ Train/Test.

## Kết luận

BT4 có bộ bằng chứng đáng kể: model 52 lớp, grid 18 cấu hình, kết quả 5-fold và lịch sử EM. Chưa thể tuyên bố mọi yêu cầu hoàn tất: Test do giảng viên cấp đầu buổi thi chưa có; còn lỗi trong script Viterbi dùng chung và chênh lệch phiên bản môi trường của checkpoint.

Nguồn đề: `docs/K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói (1).docx`, mục Bài 4 và yêu cầu kế thừa Bài 3.

## Lỗi và hạn chế cần xử lý

### BT4 01 Script Viterbi dùng chung đọc sai số chiều — cao

- Vị trí: `scripts/plot_hmm_states.py`, nhánh đọc `bundle['settings'][0]` làm `dim`.
- BT3 dùng `(dimension, states, mixtures)` nhưng BT4 dùng `(states, mixtures)`. Model BT4 hiện có settings `(8, 3)`; script cắt MFCC39 xuống 8 chiều.
- Đã tái hiện với `train/A/A01.wav`: đặc trưng `(45,39)` bị cắt thành `(45,8)`, khi score báo `operands could not be broadcast together with shapes (45,1,8) (3,39)`.
- Handoff: phân biệt schema BT3/BT4 hoặc lấy số chiều từ mô hình. Thêm kiểm tra nhánh BT4 của plotter trước khi sử dụng.
- Phạm vi: CLI BT4 chính dùng `bt4.report.viterbi_paths` và `bt4.model.viterbi`, giữ 39 chiều; không quy lỗi này cho hình Viterbi do CLI chính tạo.

### BT4 02 Script Viterbi dùng D0 thay cho D1 của BT4 — vừa

- Cùng script trên gọi `segment(..., 'D0', 'words')`; `bt4.model.crop_wave` dùng D1 cho words.
- Dù sửa số chiều, plotter vẫn có thể không tái hiện score/nhãn đã lưu vì crop khác pipeline nhận dạng.
- Handoff: dùng cùng frontend với mô hình; kiểm tra nhãn và score từng mẫu với CSV gốc. Đây là sai khác source đã xác nhận, chưa lượng hóa tác động trên toàn tập.

### BT4 03 Checkpoint và dependencies khai báo khác phiên bản — cao cho tái lập

- Model/provenance ghi Python 3.11.9 Windows; scikit-learn 1.9.1, numpy 2.4.6, matplotlib 3.11.2.
- `requirements.txt` ghi scikit-learn 1.8.0, numpy 2.4.4, matplotlib 3.10.8.
- Nạp checkpoint ở môi trường review phát `InconsistentVersionWarning` cho StandardScaler. Một WAV A01 vẫn tái hiện nhãn VC001 và score −45.03266372161937, nhưng kiểm tra một mẫu chưa chứng minh tính tương thích toàn bộ model.
- Handoff: thống nhất môi trường bàn giao với môi trường sinh checkpoint, kiểm tra trên máy thi, và lưu snapshot dependency thực tế. Không tự refit model chỉ để hết cảnh báo. Guard provenance khi refit cố ý từ chối môi trường khác; không nên bỏ guard.

### BT4 04 README placeholder không phản ánh trạng thái — vừa

- `experiments/bt4/README.md` vẫn ghi preparation only/no full task grid, dù `cv_verified/` đã có grid và selection.
- `models/bt4/README.md` cần đồng bộ với model và hướng dẫn hiện hành trong `configs/bt4/README.md`.
- Handoff: cập nhật liên kết và trạng thái sau khi chủ sở hữu duyệt, không dùng placeholder làm mô tả bàn giao cuối.

### BT4 05 Chưa có kết quả Test thi — việc còn chờ

- Đề nói Test do GV cấp đầu buổi thi. Chưa có căn cứ để điền accuracy Test hoặc coi Train demo là Test.
- Handoff: chuẩn bị lệnh `predict` theo `configs/bt4/README.md`, chạy trên thư mục GV cấp, lưu dự đoán, metrics, confusion và 5 Viterbi mẫu ngẫu nhiên trong cùng output.
- Đây là phụ thuộc dữ liệu bên ngoài theo đúng đề, không phải lỗi thuật toán.

### BT4 06 EM chạm giới hạn vòng lặp — lưu ý khi diễn giải

- `fit_summary.json`: 34/52 lớp dừng `iteration_cap`; 18/52 dừng `map_parameter_stable`.
- Có lịch sử và hình EM, nhưng không được viết cả 52 HMM đều đã hội tụ theo tiêu chí dừng. Chạm cap không tự chứng minh model sai.
- Handoff: kiểm tra độ ổn định các đường cuối từ CSV, báo cáo đúng stopping reason; chỉ kéo dài training khi có căn cứ và được yêu cầu.

## Đối chiếu từng yêu cầu Bài 4

| ID | Yêu cầu | Source hoặc artifact | Trạng thái |
|---|---|---|---|
| 4.1 | 20 speakers A–T, mỗi người 52 từ, nhãn TextLabels | `data.validate_train`, `Data/Dataset_NhanDangTuRoiRac/TextLabels.docx` | Đã kiểm tra đủ 1.040 cặp speaker/từ |
| 4.2 | Thiết lập/hiệu chỉnh chỉ trên Train, không phụ thuộc người nói | 5 fold tách 4 speakers; scaler fit Train từng fold | Có triển khai; artifact winner có 1.040 dự đoán OOF |
| 4.3 | Phân đoạn khoảng lặng và từ | `model.crop_wave`: D1, words; `figures/d1_crop_evidence.png` và stats | Có source và hình bằng chứng |
| 4.4 | MFCC cố định 39 | `model.DIM=39`; static13 + delta13 + delta-delta13 | Đã kiểm tra một WAV có 39 chiều |
| 4.5 | Thay đổi số trạng thái trong một dải | `configs/bt4/grid.json`: 3 đến 8 | Có grid 6 giá trị |
| 4.6 | Thử 1 đến 3 Gaussian mỗi state | Grid 1/2/3, tổng 18 cấu hình | Có summary và heatmap |
| 4.7 | Chọn mô hình bằng Validation/CV và báo cáo bảng accuracy | `cv_verified/summary.csv`, `accuracy_grid.png`, `selection.json` | Winner S8/M3, 5 fold hợp lệ |
| 4.8 | Refit winner trên toàn bộ Train | `models/bt4/model.pkl`, `fit_verified/` | 52 models; train IDs khớp đủ 1.040 file |
| 4.9 | EM log-likelihood qua vòng lặp của từng lớp | `fit_verified/em_history.csv`, `em_convergence.png`, `em_selected.png` | Có đủ lịch sử/hình; không gọi mọi lớp đã hội tụ |
| 4.10 | Dự đoán nhãn từng WAV Test | `bt4.cli.cmd_predict`, CSV có nhãn từ filename, status FAIL | Có code; chờ Test thi |
| 4.11 | Accuracy và confusion mô hình tối ưu trên Test | `cmd_predict`, `report.confusion` | Chờ Test thi; hình hiện tại là CV hoặc Train |
| 4.12 | Viterbi trên 5 mẫu ngẫu nhiên Test | `report.viterbi_paths`, seed, lấy PASS samples | CLI chính có code; Test chưa chạy; plotter chung có lỗi 01/02 |
| 4.13 | Chạy tại chỗ khi GV cung cấp Test | `run_bt4.py`, notebook 04 và lệnh CLI | Có entrypoint; cần rehearsal trên đúng máy và môi trường |

## Bằng chứng số liệu đã đối chiếu

| Scope | Kết quả | Cách kiểm tra |
|---|---|---|
| 5-fold CV S8/M3 | 807/1.040 = 77,596%; 0 lỗi kỹ thuật | Tính lại từ `cv_verified/S8_M3/predictions.csv`, khớp toàn bộ `metrics.json` |
| Chấm lại Train | 1.038/1.040 = 99,808%; 0 lỗi kỹ thuật | Tính lại từ `train_demo/predictions_named.csv`, khớp toàn bộ `metrics.json` |
| Model bàn giao | 52 lớp, settings 8 states/3 mixtures | Nạp model; đối chiếu training IDs với tập Train hiện tại |
| Smoke một WAV Train | A01 → VC001; score khớp CSV | Chạy frontend/scorer chính; không phải kiểm thử toàn tập |

Không có `train_demo/predictions.csv` trong checkout; file hiện diện là `predictions_named.csv`. Khi dùng tool yêu cầu CSV phải chọn tên file thực tế. Đồ thị Viterbi Train không thay thế minh chứng 5 mẫu Test theo đề.

## Kiểm thử và giới hạn review

- Bộ `tests/bt3` + `tests/bt4`: **20 passed, 3 subtests passed**, 6 warnings; không chạy lại full CV.
- Pytest ban đầu chưa có; được cài vào `/private/tmp/xltn-review-testdeps` để chạy tests, không thay dependencies của repo.
- Tests hiện không bao phủ nhánh BT4 lỗi của script Viterbi dùng chung; kết quả tests qua không loại trừ hai lỗi đã nêu.
- Không kiểm thử Windows trực tiếp, không khẳng định chạy được Test thi chưa được cung cấp.
- Source và model giữ nguyên sau review. Trạng thái tại lúc review: chưa commit/push. Bộ handoff này được đưa vào lượt bàn giao GitHub theo yêu cầu tiếp theo của người dùng.

## Điều kiện để làm response letter cuối

1. Chủ sở hữu xử lý lỗi plotter chung và chốt môi trường checkpoint.
2. Đồng bộ README placeholder và ghi rõ các giới hạn EM.
3. Tìm lại bộ bằng chứng BT3 theo [handoff BT3](../bt3/README.md).
4. Khi nhận Test BT4, điền kết quả thực tế và hình tương ứng. Trước đó chỉ có thể làm bản phản hồi tiến độ với mục chờ Test, không thể xác nhận tất cả đã hoàn thành.

Sau lượt review, người dùng đã yêu cầu tạo Word nội bộ dù còn vấn đề; bản hiện có tại `docs/Phan_hoi_tung_yeu_cau_BT1_BT4.docx`, với các thiếu sót được ghi rõ. Với BT1/BT2, khi tổng hợp tiếp phải công khai split 140/70 khác mô tả 105/105 trong đề; giữ kết quả theo đề tách khỏi cải tiến và không mặc định mọi cải tiến đều tăng Test.
