# Handoff review BT3

**BT3 · 07/12/2026.** [Notebook thi](../../../notebooks/03_BT3_MFCC_HMM_Vowel_Recognition.ipynb) và [bộ bằng chứng 26/3/3](../../../configs/bt3/EVIDENCE.md) đã được đóng gói trên nhánh bàn giao. Các nhận xét về việc thiếu artifact bên dưới ghi nhận checkout ngày 06/12.

**Xác nhận dữ liệu ngày 06/12/2026:** giảng viên đã xác nhận split nguyên âm hiện tại **140 Train / 70 Test là đúng**. Đây không phải sai lệch cần xử lý hay điều kiện chờ nghiệm thu. Đề gốc vẫn được giữ nguyên văn 105/105; số liệu kết quả báo cáo dùng split thực tế đã xác nhận.

Ngày review: 06/12/2026. Phạm vi: checkout hiện tại, mã BT3, decoder, CLI, test và yêu cầu đề thi. Không sửa thuật toán, không huấn luyện lại, không đánh giá lại toàn bộ Test. Các chỉnh sửa thử trong script Viterbi đã được hoàn tác theo yêu cầu người dùng.

## Kết luận

**Chưa đủ điều kiện xác nhận BT3 hoàn tất.** Có mã triển khai và tests qua, nhưng repo hiện tại không có checkpoint, bảng CV hay kết quả Test BT3 được README mô tả. Không được dùng các con số trong README làm kết quả đã kiểm chứng cho response letter.

Nguồn yêu cầu: `docs/K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói (1).docx`, mục Bài 3 và các mục kế thừa từ Bài 2.

## Phát hiện theo mức ảnh hưởng

### BT3 01 Thiếu bộ bằng chứng và mô hình bàn giao — cao

- Quan sát: `experiments/bt3/` chỉ có `README.md`; `models/bt3/` chỉ có `README.md`. Không có notebook BT3.
- `configs/bt3/README.md` mô tả `occupancy_warning`, `c0_centered`, `c0_final_state` cùng các kết quả 132/140, 133/140, 64/70 và 65/70; các thư mục và mô hình tương ứng không có trong checkout này.
- Tác động: chưa chạy được dự đoán từ mô hình BT3 cuối; chưa đối chiếu được grid 27 cấu hình, refit, EM, confusion và 5 đường Viterbi Test.
- Handoff: lấy lại bộ artifact từ nơi đã thực nghiệm, kèm provenance, manifest, selection, checkpoint, CSV dự đoán và hình gốc. Kiểm tra hash và khả năng nạp trước khi chấp nhận. Không tự dựng lại số liệu từ văn bản README; không tự chạy lại grid để lấp chỗ thiếu.

### BT3 02 Hướng dẫn lịch sử và trạng thái hiện hành mâu thuẫn — vừa

- README trong `models/bt3/` và `experiments/bt3/` ghi chưa có full grid/final model.
- `configs/bt3/README.md` mô tả các lượt thực nghiệm hoàn tất nhưng vẫn có đoạn lịch sử ghi Test còn reserved. Các khối lệnh dùng lại biến `run`, `model` qua nhiều phương án nên cần xác định rõ mô hình bàn giao.
- Handoff: sau khi tìm lại artifact, công bố một model/selection/decoder chính thức và bảng liên kết tới bằng chứng. Đánh dấu các đoạn lịch sử bằng scope và thời điểm, tránh đọc chúng như trạng thái hiện hành.

### BT3 03 CV phụ thuộc POSIX — giới hạn tương thích

- `src/xltn/bt3/cv.py` import `fcntl` vô điều kiện; CLI và inference import module CV.
- Tác động: Python Windows chuẩn không có `fcntl`, có thể lỗi ngay lúc import CLI, kể cả dự đoán. Hướng dẫn BT3 hiện chỉ cam kết macOS/Linux nên đây là giới hạn nền tảng, không phải lỗi trên môi trường được hướng dẫn.
- Handoff: nếu demo Windows, kiểm tra import trên máy thật và thay cơ chế khóa bằng giải pháp tương thích. Chưa sửa trong lượt review.

## Đối chiếu từng yêu cầu Bài 3

| ID | Yêu cầu | Triển khai và bằng chứng | Trạng thái |
|---|---|---|---|
| 3.1 | Nhận dạng từng WAV và Đúng/Sai theo nhãn | `inference.predict`, `evaluation.prediction`; một dòng cả khi xử lý lỗi | Có mã, thiếu đầu ra Test cuối |
| 3.2 | Phân đoạn nguyên âm và khoảng lặng | `model.sequence`: D0, giữ toàn vùng nguyên âm theo thời gian | Có mã; chưa xác minh frontend của model cuối vì thiếu artifact |
| 3.3 | MFCC 13, 26, 39; thêm delta và delta-delta | `features.extract`, `model.scores`: static 13 rồi các khối động | Có mã và kiểm thử |
| 3.4 | nStates 3/4/5 và nMixes 1/2/3 | `configs/bt3/grid.json`, `cv.run` kiểm tra đúng 27 cấu hình | Có mã; thiếu bảng CV |
| 3.5 | Validation/CV để chọn mô hình | 5 fold tách người nói, scaler chỉ fit frames Train từng fold; chỉ ứng viên đủ 5 fold hợp lệ được chọn | Có mã; thiếu predictions/status/selection |
| 3.6 | Refit phương án thắng trên toàn bộ Train | `inference.fit` kiểm tra selection và provenance rồi fit toàn Train | Có mã; thiếu model cuối và lịch sử refit |
| 3.7 | Vẽ log-likelihood EM theo vòng lặp cho từng nguyên âm | `report.training_curves`; lịch sử từng lớp và retry từ trainer | Có mã; thiếu 5 hình và history thực tế |
| 3.8 | Accuracy và confusion của model tối ưu trên Test | `report.evaluate` có FAIL và highlight đúng nhiều/nhầm nhiều | Có mã; thiếu kết quả Test |
| 3.9 | Viterbi trực quan trên 5 mẫu ngẫu nhiên Test | `scripts/plot_hmm_states.py`, seed và states.csv; có tùy chọn final-state | Có mã; thiếu hình, selection và scores để kiểm chứng |
| 3.10 | Chỉ Train dùng hiệu chỉnh, không phụ thuộc người nói | Fold speaker-disjoint; `predict` có cờ cho phép official Test | Có cơ chế; README cho biết Test từng được xem trước, cần công khai khi báo cáo cải tiến |
| 3.11 | Dữ liệu 105 Train và 105 Test theo đề | Bộ nguyên âm đang dùng 140 Train và 70 Test, đã được người dùng xác nhận ở công việc trước | Khác mô tả đề; cần ghi rõ trong báo cáo |
| 3.12 | Trình bày step-by-step bằng hình và số liệu | Có chức năng xuất hình, chưa có bộ bàn giao BT3 hiện diện | Chưa đủ bằng chứng |

BT3 giữ chuỗi MFCC toàn crop thay vì lấy 1/3 giữa như BT2. Đây là lựa chọn đã mô tả trong README để giữ diễn tiến thời gian cho HMM; khi trình bày yêu cầu kế thừa từ BT2 phải giải thích rõ thay đổi này và dẫn đối chứng crop nếu có, không coi là chi tiết ngầm định.

## Kết quả review đã chạy

- `unittest discover -s tests/bt3 -v`: 8 tests qua.
- Bộ kết hợp pytest BT3/BT4: 20 tests qua và 3 subtests qua. Pytest được cài vào thư mục tạm, không thay requirements hay môi trường dự án.
- Tests kiểm tra decoding, workflow, fold, retry và guard; không chứng minh grid CV hoặc model bàn giao đã tồn tại.
- Không xác nhận các accuracy BT3 từ README; không huấn luyện/retest để phục dựng artifact thiếu.

## Thứ tự bàn giao tiếp

1. Tìm lại và kiểm tra bộ artifact BT3 gốc.
2. Chốt model và decoder dùng để báo cáo; đối chiếu provenance và dữ liệu.
3. Đồng bộ README với artifact thực tế, xuất lại hình từ số liệu đã xác minh nếu cần.
4. Chỉ sau đó đưa BT3 vào response letter kết luận hoàn thành; ghi rõ scope CV/Test và việc Test đã được xem trong nghiên cứu trước.

Xem tiếp [handoff BT4](../bt4/README.md).
