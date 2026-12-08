# Tiến độ và bàn giao review bốn bài tập

**BT3 · 07/12/2026.** [Notebook thi](notebooks/03_BT3_MFCC_HMM_Vowel_Recognition.ipynb) và [bộ bằng chứng 26/3/3](configs/bt3/EVIDENCE.md) đã được đóng gói trên nhánh bàn giao. Các nhận xét về việc thiếu artifact bên dưới ghi nhận checkout ngày 06/12.

**Xác nhận dữ liệu ngày 06/12/2026:** giảng viên đã xác nhận split nguyên âm hiện tại **140 Train / 70 Test là đúng**. Đây không phải sai lệch cần xử lý hay điều kiện chờ nghiệm thu. Đề gốc vẫn được giữ nguyên văn 105/105; số liệu kết quả báo cáo dùng split thực tế đã xác nhận.

Cập nhật ngày **06/12/2026**. Đây là tài liệu kiểm tra nội bộ; template và giới hạn báo cáo nộp cuối được xử lý riêng. Trạng thái dưới đây dựa trên source, artifact đang có và các kiểm tra đã thực hiện trong phiên review, không thay cho nghiệm thu của giảng viên.

## Bài nào có thể nghiệm thu

| Bài | Trạng thái hiện tại | Bằng chứng và kết quả | Điều kiện hoặc việc còn lại |
|---|---|---|---|
| **BT1** | **Có thể đưa vào nghiệm thu kỹ thuật** cho pipeline và kết quả hiện có | Đủ FFT512/1024/2048, mẫu năm lớp, dự đoán từng file, Train/Test, confusion; FFT thô 56/70 (80,00%), FFT512+L2 61/70 (87,14%) Test | Split 140/70 đã được giảng viên xác nhận; highlight đã kiểm tra đúng; hồ sơ nộp cuối xử lý riêng |
| **BT2** | **Có thể đưa vào nghiệm thu kỹ thuật** cho phần cơ bản và K-means theo đề | MFCC13 K1–K5, model và số liệu; K4 theo đề 64/70 (91,43%) Test; Hard K2 bổ sung 60/70 (85,71%) | Hard K2 không tốt hơn K4 trên Test; giữ hai scope riêng. Không cần mở thêm nghiên cứu chỉ để săn điểm. Split 140/70 đã được giảng viên xác nhận |
| **BT3** | **Chưa thể nghiệm thu kết quả thực nghiệm** | Có source grid 27 cấu hình, refit, predict, EM, confusion, Viterbi; tests qua | Thiếu model, bảng CV, selection, EM, predictions và hình Test trong checkout/remote. Không xác nhận các accuracy trong README khi chưa có artifact |
| **BT4** | **Có thể nghiệm thu phần triển khai và bằng chứng CV/Train có điều kiện**; chưa nghiệm thu trọn bài | Đủ 20×52=1.040 Train, MFCC39, grid 18 cấu hình, model 52 lớp; CV S8/M3 807/1.040 (77,60%), Train 1.038/1.040 (99,81%) | Xử lý plotter dùng chung, môi trường checkpoint và README; Test thi chờ GV cung cấp. Không gọi Train accuracy là Test accuracy |

BT1/BT2 có thể chuyển cho reviewer ngay khi bộ tài liệu mới được đưa lên GitHub. BT3 review được source nhưng chưa đủ để review kết quả. BT4 review được kết quả CV/Train, với các vấn đề công khai bên dưới.

## Những việc cần sửa và tối ưu

### BT1 và BT2

- Giữ cấu trúc source hiện tại; các module mô hình vẫn có phụ thuộc thực tế. Hướng dẫn: [configs/vowels/README.md](configs/vowels/README.md).
- Đã kiểm tra highlight confusion: BT1 FFT512 đúng nhiều nhất /i/=13, nhầm /u/→/i/=5; BT2 K4 đúng nhiều nhất /i/=14, nhầm /e/→/a/=2. Hai hình trong Word khớp byte với PNG đã kiểm tra; đã gỡ ghi chú chờ duyệt.
- Tiếp tục tách phương pháp bắt buộc, phần nâng cao trong đề và cải tiến của nhóm. L2 tăng Test BT1; Hard K2 không tăng Test so với K4 BT2.
- Nhãn biên Histogram đã được đánh tay để làm dữ liệu tinh chỉnh kỹ hơn, theo xác nhận của người dùng ngày 06/12/2026. Đây không phải lỗi còn mở; dữ liệu tinh chỉnh không tự thay thế một đánh giá biên độc lập.

### BT3

Chi tiết: [handoff BT3](docs/handoff/bt3/HANDOFF_BT3_20261208.md).

1. Lấy lại artifact gốc từ người thực nghiệm: CV/selection/checkpoint/refit/EM/Test/Viterbi, kèm provenance và manifest. Không dựng lại kết quả từ README hay tự chạy grid để lấp chỗ thiếu.
2. Chốt model và decoder bàn giao: any-end hay final-state; tên “final_state” không đồng nghĩa bản cuối đã nghiệm thu.
3. Đồng bộ hướng dẫn với artifact thực tế và công khai việc Test đã được xem trước nếu trình bày cải tiến.
4. Nếu cần chạy Windows, xử lý phụ thuộc `fcntl` trong CV/chuỗi import CLI; hiện hướng dẫn BT3 chỉ cam kết macOS/Linux.
5. Nêu lý do dùng toàn crop theo thời gian thay cho 1/3 giữa của BT2 và dẫn đối chứng crop khi có.

### BT4

Chi tiết và cách tái hiện: [handoff BT4](docs/handoff/bt4/HANDOFF_BT4_20261208.md).

1. **Lỗi plotter dùng chung:** `scripts/plot_hmm_states.py` hiểu `(states, mixtures)` của BT4 như schema BT3, cắt MFCC39 thành 8 chiều; đã tái hiện lỗi broadcast trên A01. Script cũng dùng D0 thay D1. CLI BT4 chính dùng frontend và plotter riêng, không quy lỗi này cho CLI chính.
2. **Môi trường model:** checkpoint lưu StandardScaler scikit-learn 1.9.1 trong khi requirements khai báo 1.8.0; đã có cảnh báo khi nạp. Thống nhất môi trường và kiểm tra trên máy thi trước bàn giao.
3. **Diễn giải EM:** 34/52 lớp dừng do `iteration_cap`, 18/52 do `map_parameter_stable`; không viết mọi lớp đã hội tụ. Chỉ tăng training khi có lý do và được giao thực hiện.
4. Đồng bộ README placeholder; chốt lệnh chấm WAV, kiểm tra nhãn filename và xuất CSV/confusion/Viterbi khi nhận Test thi.
5. S8 là biên trên của dải state đã khảo sát, chưa chứng minh tối ưu toàn cục. Chưa cần tự mở rộng grid trong lượt chuẩn bị review.

**Các lỗi trên chỉ được ghi nhận, chưa sửa theo chỉ dẫn người dùng. Không thay thuật toán, checkpoint hoặc dữ liệu để chuẩn bị handoff.**

## Tài liệu reviewer nên đọc

1. [Đề gốc](<docs/K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói (1).docx>).
2. [Word phản hồi từng yêu cầu](docs/Phan_hoi_tung_yeu_cau_BT1_BT4.docx): nguyên văn đề, 64 mục phản hồi trong khung và 22 hình. Đây là bản nội bộ còn cập nhật, không phải báo cáo nộp cuối.
3. [README chạy chương trình](README.md), [cấu trúc BT1/BT2](configs/vowels/README.md), [BT3](configs/bt3/README.md), [BT4](configs/bt4/README.md).
4. Hai handoff ở trên, source trong `src/xltn/`, scripts và `tests/`.
5. `configs/vowels/delivery_registry.json` dẫn checkpoint và kết quả BT1/BT2; `models/vowels/`, `experiments/bt1_bt2/final/{training,official,oof}/` và `experiments/bt2/` giữ số liệu/đối chứng.
6. BT4: `models/bt4/model.pkl`, `experiments/bt4/cv_verified/`, `figures/`, `fit_verified/`, `train_demo/`. Winner CV có predictions/metrics/confusion đầy đủ; chỉ summary của các cấu hình còn lại được đưa lên GitHub, không phải toàn bộ fold checkpoints.

Hình trong Word đã được nhúng, reviewer không cần thư mục `outputs/` để đọc tài liệu. Bản vẽ lại khi chạy nằm trong `outputs/` và tiếp tục được ignore.

## Mốc kiểm tra GitHub trước khi bàn giao

Đã đọc nhánh `main` trực tiếp qua connector GitHub ngày 06/12/2026. Commit remote và HEAD local cùng là:

`8d2f3e0a27b0065e40bf34b954587611184a72f4`

Repository: [anh1303/GMM-HMM_CuoiKy_XLTN_2026](https://github.com/anh1303/GMM-HMM_CuoiKy_XLTN_2026/tree/8d2f3e0a27b0065e40bf34b954587611184a72f4).

**Tại mốc kiểm tra trước commit bàn giao, bộ review cập nhật chưa lên đủ GitHub.** Source, đề, dữ liệu, checkpoint BT1/BT2 và BT4 cùng các kết quả đã track có trên commit này. Các mục sau mới ở local hoặc khác remote:

- README tổng tiến độ này; Word nội bộ; hai README handoff; README cấu trúc BT1/BT2.
- README gốc, scripts README, notebook BT1 đang có thay đổi local; notebook BT1 có thay đổi sẵn trước cleanup, cần kiểm tra diff trước khi đưa vào commit.
- Bốn script nghiên cứu BT2/đánh giá Train trước đây bị ignore: `bt2_targeted_refinement.py`, `bt2_compare_k.py`, `bt2_compare_k_test.py`, `evaluate_training_vowels.py`.
- Kết quả so sánh bổ sung BT2 tại `experiments/bt2/hard_vs_kmeans_k2_k5/` và `hard_vs_kmeans_test_k2_k5/` trước đây bị ignore.
- Artifact BT3 được README mô tả **không có cả ở local lẫn commit remote đã kiểm tra**. Đây là thiếu bằng chứng, không chỉ quên push.

Danh mục đối chiếu từng file: [github_review_inventory.csv](docs/handoff/github_review_inventory.csv). `ON_GITHUB_SAME` nghĩa là nội dung file local khớp blob ở commit remote trên; `LOCAL_DIFFERS` cần review diff; `LOCAL_ONLY` chưa có trên remote. Danh mục không tự chứng minh chương trình chạy đúng hay nguồn gốc thí nghiệm hợp lệ. README tổng kết, inventory và JSON tổng hợp kiểm tra được loại khỏi kiểm tra hash tự tham chiếu; cả ba là file local mới tạo.

Kết quả inventory: **5.093 file khớp GitHub, 4 file local khác remote, 83 file chỉ có local**, chưa tính ba file tổng kết tự tham chiếu nêu trên. Cả **106 đường dẫn file/thư mục trong registry BT1/BT2** tồn tại trên đĩa và trong cây commit remote. Xem [JSON tổng hợp](docs/handoff/github_review_summary.json). Đây là kiểm tra độ đầy đủ đường dẫn và nội dung Git, không thay kiểm tra hash provenance của từng thí nghiệm.

### Gitignore sau rà soát

- Bổ sung ignore `~$*` cho file khoá Office và `/docs/*_preview.pdf` cho bản xuất kiểm tra tạm.
- Giữ ignore môi trường, cache, log, secrets, outputs, report/plan local và artifact lớn có thể tạo lại. Không ignore Word nội bộ/handoff/đề/dataset/model cần cho review.
- Thêm ngoại lệ rõ ràng cho ba script BT3 đã track (plotter/C0/crop) để rule scripts không che các thay đổi khi quản lý sau này.
- Mở ngoại lệ cho bốn script BT2 và hai bộ so sánh bổ sung để có thể commit bộ review đầy đủ. Thay gitignore chưa tự đưa chúng lên GitHub.
- Chưa mở blanket ignore exception cho mọi model/experiment BT3: chưa có bộ artifact chính thức để chọn. Khi nhận lại artifact cần chọn đúng thư mục và thêm ngoại lệ tương ứng.

### Theo dõi bàn giao external review

1. Đã rà diff notebook BT1 và bộ tài liệu/scripts/evidence local trong lượt chuẩn bị push. Giữ nguyên nội dung notebook có sẵn.
2. Người dùng đã yêu cầu commit/push bộ tài liệu, source và evidence. Các mục LOCAL_ONLY/LOCAL_DIFFERS trong inventory là so với commit gốc ở trên, không phải trạng thái thiếu của commit bàn giao. Khi đọc tài liệu trên GitHub, dùng commit chứa tài liệu này; xác minh SHA remote sau push.
3. Reviewer nhận link commit cụ thể thay vì chỉ link `main` để tránh đổi nội dung khi đang review.
4. Giao source review BT3 với nhãn thiếu artifact; chưa yêu cầu reviewer xác nhận accuracy hay nghiệm thu trọn bài BT3.
5. External reviewer chưa cần chạy lại full CV/refit/Test. Ưu tiên audit source, đối chiếu dự đoán đã lưu và test tập trung; chỉ chạy thí nghiệm mới khi thống nhất mục tiêu.

## Kiểm tra đã có và giới hạn

- BT1/BT2: 11 delivery tests qua; hai CLI mặc định chạy thành công trên kết quả đã lưu.
- BT3/BT4: 20 tests và 3 subtests qua; có các lỗi ngoài phạm vi tests như handoff mô tả.
- BT4: đã tính lại metrics từ CSV winner CV/Train và đối chiếu training IDs/model; smoke một WAV tái hiện score.
- Đợt rà bàn giao kiểm tra file registry và hash ở Git, không huấn luyện lại hay chạy full Test; không dùng test pass để kết luận mọi yêu cầu đã đạt.
- Chưa kiểm tra trực tiếp Windows, chưa có Test BT4 thi, chưa có artifact BT3. Bộ source, tài liệu và bằng chứng hiện có được chuẩn bị để commit/push theo yêu cầu; không liên hệ external reviewer. Không thể đưa lên những artifact BT3 chưa có trên đĩa.

## Nguồn bổ sung của quyết định BT2

[Handoff nghiên cứu BT2](docs/handoff/bt2/README.md) lưu giải thích correctness, đối chứng và quyết định giữ K4 cùng Hard K2. [Mục tra cứu bằng chứng](docs/handoff/bt1_bt2_evidence.md) dẫn các artifact cần đối chiếu. Các tài liệu này được chuyển từ báo cáo local đã giữ lại, không chạy nghiên cứu mới.

### Kiểm tra bộ file chuẩn bị push

Bản checkout chỉ chứa các file đã stage đã chạy qua **31 tests và 3 subtests** của presentation, BT3 và BT4; 6 warnings gồm cảnh báo phiên bản checkpoint đã nêu trong handoff. Source bốn script BT2 và code cells notebook BT1 đã qua kiểm tra cú pháp có xử lý IPython magic. Không có Office lock file hoặc outputs trong bộ track. Kiểm tra này không huấn luyện grid hay đánh giá lại toàn bộ Test.


## Cập nhật nghiệm thu ngày 08 tháng 12 năm 2026

Mục này thay thế các trạng thái BT3/BT4 ở mốc review06/12 phía trên. Đánh giá theo hướng thực dụng: các điểm minor được ghi để sửa nhanh, không ngăn PASS phần kỹ thuật.

- **BT3 PASS kỹ thuật:** đã có đầy đủ model/notebook/grid27/refit/EM/70 dự đoán Test/confusion/5 Viterbi. 278hash khớp; CV134/140, model demo26/3/3 đạt69/70 Test đã xem. Ghi chú cần chốt cách gọi winnerCV26/4/1 và model demo đồng hạng chọn tạm sau Test; không gọi kết quả là blind.
- **BT4 PASS triển khai, sẵn sàng nhận Test thi:** lỗi plotter39chiều/D1 đã sửa và có tests. Đã có requirements/freeze môi trường Windows riêng. Test thi chờ theo lịch cấp dữ liệu của đề; không phải bug hiện tại. Môi trường chung macOS vẫn có cảnh báo version, phải chạy đúng môi trường khi demo.
- Lượt hiện tại:24tests và3subtests qua;5đường Viterbi BT3 tái hiện;A01BT4 khớp score. Không refit hoặc full-test lại. Notebook outputs đã lưu không có error output; chưa Run All lại tại phiên này.
- Handoff cũ đã được thay bằng [BT3 ngày08/12](docs/handoff/bt3/HANDOFF_BT3_20261208.md) và [BT4 ngày08/12](docs/handoff/bt4/HANDOFF_BT4_20261208.md); Word đã cập nhật từng yêu cầu, giữ nguyên văn đề.
