# Ranh giới trách nhiệm và đóng góp

Cập nhật 01/12/2026. Chủ workspace phụ trách BT1–BT2; teammate phụ trách BT3–BT4. Nhóm vẫn làm đủ bốn bài. Chưa có danh tính Git được xác nhận trong phân công, không suy tên tác giả từ file chưa commit.

| Phạm vi | Trách nhiệm tiếp theo | Bằng chứng đã có |
|---|---|---|
| Nền tảng | Chung, review trước khi đổi contract | Phase00 audit/reproduction; Phase01 DSP/CV/cache và preparation HMM pilots |
| BT1–BT2 | Chủ workspace | Phase02–03 provisional CV, implementation và cải tiến; không gán tác giả mới cho code nền tảng |
| BT3–BT4 | Teammate | Nhận handoff và phát triển task modules; pilot hiện hữu chưa phải BT3/BT4 hoàn chỉnh |
| Tích hợp | Hai thành viên | Chốt split với GV, kiểm tra API, merge, báo cáo chung và yêu cầu Teams |

Git hiện tại: branch main, HEAD4d0a462; ba commit tài liệu. Phần lớn source/data/artifacts chưa tracked. Phân công mới là trách nhiệm phát triển tiếp theo, không chứng minh ai đã viết từng dòng. Git author không thay đổi.

Đề xuất main tích hợp; feature/bt1-bt2 của chủ workspace; feature/bt3-bt4 của teammate. Chưa tạo branch/commit/push trong đợt này vì working tree chung đang có nhiều file chưa tracked. Khi bắt đầu commit: chọn allowlist code/config/docs, kiểm tra diff, không add toàn bộ data/cache/pickle/upstream snapshot. Hai người dùng checkout/worktree riêng khi đã có commit nền tảng hợp lệ.

Task ownership: src/xltn/bt1, bt2 và configs/experiments/models/tests cùng namespace thuộc phạm vi BT1–BT2; bt3,bt4 cho teammate. `src/xltn/common` công bố interface; implementation flat DSP hiện hữu được giữ nguyên để tương thích. Shared Core changes: issue mô tả bug/API, thống nhất contract, test nhỏ và review cả hai người. Mỗi thay đổi dùng config version và run mới; không ghi đè cache/run cũ. Thay đổi riêng bài phải nằm trong task module. Không import HMM từ BT1/BT2. IDs contribution toàn nhóm được đăng ký trước khi thêm; tracker riêng ghi lịch sử kết quả, không đổi kết luận cũ âm thầm.
