# XLTN – Phase 00: Kiểm kê dữ liệu và tái lập mã nguồn tham chiếu

**Trạng thái:** Kế hoạch tiền triển khai, chưa phải kế hoạch thực nghiệm chính thức của BT1–BT4.  
**Mục tiêu:** Thu thập bằng chứng để chốt các quyết định về dữ liệu, phương pháp và chi phí tính toán; không tối ưu trên tập test.  
**Hạn nộp theo đề:** 20:00 ngày 11/12/2026 (giờ Việt Nam); link đóng sau 5 phút.

## 0. Chỉ dẫn cho Codex

Thực hiện toàn bộ Phase 00 trong workspace hiện tại. Đọc đề DOCX trước, sau đó đọc tài liệu theo bảng nguồn bên dưới. Không tự giả định đã có dữ liệu, không sửa dữ liệu gốc, không ghi đè code cũ, không triển khai toàn bộ BT1–4 trong phase này. Chỉ tạo script kiểm kê, code tham chiếu tái lập, smoke test và báo cáo. Nếu một nhánh bị thiếu dữ liệu/quyền truy cập, ghi BLOCKED và tiếp tục những nhánh độc lập. Không tải dữ liệu không rõ nguồn gốc, không xuất audio cá nhân lên dịch vụ ngoài, không commit dữ liệu giọng nói nếu chưa được phép. Không đưa thông tin định danh trực tiếp của người nói vào báo cáo.

Giữ nguyên repo nếu đã tồn tại; không reset, force push, checkout làm mất thay đổi hoặc tự ý push. Dùng thư mục riêng `preflight/` hoặc quy ước đang có. Không tự cài dependency toàn hệ thống; dùng môi trường cô lập. Ghi rõ OS, CPU, Python, package versions, seed, command, runtime, git commit nguồn (nếu có), lỗi và thay đổi tương thích. Chạy các lệnh thực tế, không chỉ viết script. Mọi kết quả phải phân biệt `PASS`, `FAIL`, `BLOCKED`, `NOT_RUN`, `SYNTHETIC_ONLY`.

## 1. Kiểm kê đề và truy xuất nguồn

| ID | Nguồn (tìm theo tên, kể cả Unicode NFC/NFD) | Phần ưu tiên | Công việc |
|---|---|---|---|
| S00 | K23KTMT_Yêu cầu bài thi CK_Phân tích phổ và nhận dạng tiếng nói.docx | Toàn bộ 7 trang | Trích yêu cầu và đối chiếu checklist |
| S01 | Chapter6_SPEECH SIGNAL PROCESSING_NKDuy.pdf | Lecture 6.2–6.3 | STE, MA, ZCR, ngưỡng speech/silence, phân tích phổ |
| S02 | Hands-on lab on Speech Processing-Time-domain processing_2021.pdf | Section 2, sample code pp. 8–10 | Hoàn thiện đoạn `%INSERT CODE`, chạy thử VUS |
| S03 | Hands-on lab on Speech Processing-Frequency-domain processing_2021.pdf | Section 1, code MATLAB | Waveform, narrowband/wideband spectrogram, FFT; pitch nếu dữ liệu cho phép |
| S04 | Short-Term Frequency Domain Processing of Speech_IIT GUWAHATI Virtual Lab.pdf | Procedure | Code Scilab: FFT, log spectrum, STFT, cửa sổ; kiểm tra trục Hz |
| S05 | Spectrogram-Cepstrum-and Mel-Frequency Analysis_CMU.pdf | Cepstrum, mel, MFCC | Đối chiếu chuỗi FFT–Mel–log–DCT |
| S06 | Rabiner_Schafer_Introduction to digital speech processing_2008.pdf | §5.6.3, Fig. 5.7–5.8 | So sánh đường bao phổ và Mel cepstrum, quy ước tính |
| S07 | CITA_SoSanhPhuongPhapDuongBaoPhovaPhuongPhapAnhPhoTrongTimKiemAmNhac_NKDuy_2021.pdf | §2, §3.1 | Kiến trúc template matching, MFCC, K-means, Euclidean |
| S08 | Luận văn_PHÂN TÍCH FORMANT CÁC NGUYÊN ÂM_PĐThiện_2021.pdf | Ch. 2–3 | Cepstrum/liftering, F1 F2 F3, kiểm tra thủ công |
| S09 | mml-book.pdf | Ch. 11, §11.1–11.4 | GMM, trách nhiệm, EM, convergence |
| S10 | A tutorial on HMM and selected applications in speech recognition_Rabiner_1989.pdf | §III–IV và phần isolated-word recognition | Forward/Backward, Viterbi, Baum–Welch, topology, continuous emissions; PDF scan, dùng trang ảnh nếu cần |
| S11 | Slide_Nhận dạng tiếng nói rời rạc với HMM_NKDuy.pdf | pp. 8, 11–19 | MFCC, HMM, demo; URL GitHub ở trang 17 |
| S12 | Luận văn_Nhận dạng tiếng nói_LNHuy_2018.pdf | Ch. 1–4 | MFCC, HTK, HInit/HRest/HERest/HVite/HResults, thiết kế thực nghiệm |
| S13 | Paper_2017_CITA_Hoa_ĐiềuKhiểnBằngGiọngNói.pdf | §4, Tables 1–2 | 39 đặc trưng, covariance đường chéo, states/mixtures, thiếu dữ liệu khi tăng độ phức tạp |
| S14 | A ROBUST SPEAKER CLUSTERING ALGORITHM (2003).pdf | §2–3 | Ergodic HMM, merging kiểu BIC; nguồn tham khảo về đa dạng giọng, không phải bài bắt buộc |

Tạo `preflight/source_inventory.md` với tên/path, phần đã đọc, link/đoạn code, nguồn và giấy phép nếu thấy, lệnh chạy, tình trạng. Không tuyên bố đọc toàn bộ tài liệu dài nếu chỉ đọc phần liên quan. Đối chiếu các điểm bất nhất: BT4 đoạn cuối nhắc nguyên âm dù input là 52 từ, link dữ liệu BT4 trống trong bản DOCX đã xem; BT2 phần K-means gọi là nâng cao để đạt tối đa, nhưng bảng K=2..5 vẫn là đầu ra cần có nếu nhắm đủ điểm; BT1 yêu cầu FFT N điểm nhưng không quy định rõ biểu diễn phổ magnitude/power hay one-sided/full; BT3 không nói rõ dùng toàn đoạn hữu thanh hay 1/3 giữa, cần so sánh trên validation nếu có. Slide 19 ghi “0.98 %”, slide 18 nêu train 167/test 84: không tự diễn giải thành 98% nếu không có bằng chứng tái lập.

## 2. Kiểm kê dữ liệu đầu vào (chỉ đọc)

### 2.1 Tìm dữ liệu

- Tìm thư mục `NguyenAmHuanLuyen-16k`, `NguyenAmKiemThu-16k`, dữ liệu 20 người A–T, `TextLabels`, mọi WAV/FLAC/MP3, ZIP/7z/TAR, MAT, code .m/.sce/.py/.ipynb, requirements, README, model có sẵn. Kiểm tra Unicode, extension hoa/thường, đường dẫn có dấu cách. Kiểm kê archive trước khi giải nén; nếu cần giải nén, dùng thư mục riêng, chống path traversal.
- Tìm sample lab `H.22.16k.wav`, `sample.wav`, `SA2.wav`, các frame voiced/unvoiced/silence, `*-sin.wav`, `*-swn.wav`, dữ liệu demo repo. Không lấy test chính thức làm dữ liệu hiệu chỉnh hoặc thay thế mẫu lab mà không ghi rõ.
- Nếu BT4 chưa có tập train, nêu chính xác tài liệu nào thiếu link và cần người dùng cung cấp. Không cố tìm tập test BT4 trước giờ thi.

### 2.2 Manifest và chất lượng

Tạo `preflight/manifests/train_vowels.csv`, `train_words.csv`, `reference_audio.csv` nếu có. Trường tối thiểu: `file_id,relative_path,split,speaker_id,label_id,label_raw,sample_rate,channels,subtype,n_samples,duration_s,sha256,decode_status,peak,rms,clipping_ratio,dc_offset,silence_ratio_est,notes`. Đo silence bằng phương pháp sơ bộ đã ghi rõ; không coi là ground truth. TextLabels: phát hiện encoding/BOM, delimiter, Unicode, mapping chính xác filename -> label, số label, thứ tự, collision; không đoán nhãn từ basename nếu chưa hiểu quy tắc.

Tập vowel train dự kiến 21 người × 5 nguyên âm = 105; test dự kiến 21 × 5 = 105. Word train dự kiến 20 × 52 = 1040, 52 lớp; kiểm tra số thực, cặp speaker-label thiếu/lặp, distribution. Kiểm tra tính độc lập người nói train/test dựa trên ID đã xác thực; ID có thể bị tái sử dụng, không kết luận hai người là một chỉ từ tên file. Dò SHA256 và hash PCM chuẩn hóa để phát hiện trùng chính xác giữa train/test; nếu nghi trùng gần, báo cờ, không tự xóa. Kiểm tra audio hỏng, all-zero, file ngắn, stereo, sample rate khác 16 kHz, clipping, duration outlier. Giữ nguyên dữ liệu; mọi chuyển đổi đặt ở derived cache.

**Tập test BT1–3:** chỉ kiểm kê metadata cấu trúc/số lượng/khả năng decode và kiểm tra overlap phục vụ integrity; tránh xem waveform/đặc trưng phân bố, thống kê theo lớp, đo accuracy, chọn ngưỡng hoặc nghe mẫu test để thiết kế. Báo cáo riêng `test_integrity.json` (không đưa thống kê tín hiệu test vào phần thiết kế). Tập test BT4 chưa có là trạng thái đúng dự kiến.

### 2.3 Khảo sát train (không dùng test)

- Tạo bảng min/p05/median/p95/max duration, sample rate, clipping, SNR proxy (nếu xác định được vùng lặng), số frame trước và sau trim, số file lỗi, số lớp và số mẫu mỗi speaker/lớp.
- Vẽ histogram duration, RMS, độ dài vùng speech ước tính; waveform + STE/MA/ZCR + spectrogram + biên speech ước tính cho 1–2 ví dụ mỗi nguyên âm và 6–10 từ đa dạng (chọn theo quy tắc đã ghi). Với train vowel: đánh dấu vùng 1/3 giữa; báo số frame hợp lệ và tỷ lệ trường hợp quá ngắn. Với word: kiểm tra phụ âm đầu/cuối yếu, khoảng lặng nội bộ, không cắt chỉ 1/3 giữa.
- Lập danh sách 10–15 utterance train khó để người dùng có thể nghe/đánh dấu biên tham chiếu sau, không tự gọi biên heuristic là nhãn thật. Đếm số frame có thể dùng cho từng state/mixture tại các cấu hình dự kiến; cảnh báo thiếu occupancy, không cam kết độ chính xác.
- Nếu có thể trích formant bằng cepstrum/LPC ở một tập con train, chỉ thực hiện sanity check (F1<F2<F3, tỷ lệ missing, kiểm tra đỉnh trên envelope), không dùng label làm điều kiện giới hạn tìm peak; không tuyên bố sai số nếu không có ground truth.

Deliverable: `preflight/data_audit.md`, `preflight/train_summary.csv`, `preflight/test_integrity.json`, `preflight/figures/`.

## 3. Tái lập mã nguồn trong tài liệu trước khi phát triển giải pháp

### R1 – Time-domain lab (ưu tiên cao)

- Hoàn thiện code mẫu MATLAB pp. 8–10, lưu bản gốc tham chiếu/ghi chép và bản hoàn chỉnh tách riêng; `wavread` cũ có thể đổi sang `audioread` nếu phù hợp, ghi rõ patch. Nếu không có MATLAB/Octave, port sát thuật toán sang Python NumPy/SciPy, giữ tham số và nêu là port chứ không phải chạy gốc. Chỉ gọi một phiên bản là reproduced nếu có đúng input và output đối chiếu được.
- DC removal, Hamming 30 ms, hop 10 ms; STE/ZCR; thử các ngưỡng mẫu `mean(E)/2` và `1.5*mean(ZCR)-0.3*std(ZCR)` đúng convention của source; xử lý điều kiện còn thiếu theo mô tả, báo mọi lựa chọn. Ghi cách tính frame count và tọa độ thời gian, categorical interpolation giữ nhãn hợp lệ (nearest hoặc biên đoạn; các interpolation khác chỉ minh họa).
- Xuất waveform + STE + ZCR + VUS/speech mask. Kiểm thử synthetic silence, sine, noise có seed cố định; không gọi đây là kết quả trên speech dataset. Nếu chỉ có dữ liệu train của đề thì dùng để kiểm tra tương đương định tính, không claim tái lập số liệu gốc.

### R2 – Frequency-domain lab / IIT Scilab

- Tái chạy hoặc port code mẫu: narrowband 30 ms / hop 10 ms, wideband 5 ms với hop đúng đoạn code nguồn; giữ tham số FFT của nguồn; FFT toàn tín hiệu và FFT frame, log magnitude/power theo quy ước từng nguồn, STFT. So sánh trục frequency bằng `fftfreq`/`rfftfreq`, sửa lỗi convention của mã cũ chỉ ở bản port và ghi chú.
- Test sine tần số biết trước, vị trí peak, tần số Nyquist, giá trị hữu hạn trên silence, expected frame count, đơn vị dB. Xuất ảnh spectrogram trên cùng audio và cùng thang dB nếu có thể. Không nhầm tăng N_FFT do zero padding với tăng độ phân giải vật lý.

### R3 – MFCC pipeline

- Tái hiện chuỗi pre-emphasis -> framing -> Hamming -> FFT -> Mel filter bank -> log -> DCT. Dùng cấu hình ghi rõ sr, frame/hop, n_fft, n_mels, fmin/fmax, mel convention, normalization, log base, DCT type, include c0 hoặc replace c0 bằng log-energy, padding/center. Đề BT2 cho phép librosa/Voicebox. Tạo reference tối thiểu bằng NumPy/SciPy và so sánh với thư viện ở cùng convention nếu có; không mặc định các thư viện giống nhau. Ghi sai số thực tế hoặc khác biệt công thức, không đặt tolerance tùy tiện.
- Xác minh `(T,13)`, `(T,26)`, `(T,39)` với delta và delta-delta; xử lý chuỗi ngắn bằng width hợp lệ hoặc padding có tài liệu. Trình bày 1 log-Mel/MFCC heatmap từ train. Không dùng CMVN per-utterance rồi lấy trung bình MFCC tĩnh cho BT2 vì sẽ triệt tiêu vector trung bình.

### R4 – GMM/EM sanity check

- Tái hiện ví dụ phương pháp Ch.11 MML trên dữ liệu Gaussian mixture 2D tổng hợp có seed, dùng sklearn hoặc code NumPy tối giản nếu có sẵn. Đồ thị log-likelihood từng vòng, kiểm tra weights sum=1, covariance dương, log-likelihood hữu hạn, hội tụ; nếu dùng sklearn monitor/lower_bound phân biệt average log-likelihood và total. Không nhầm GMM EM với Baum–Welch cho HMM. Có thể làm toy HMM 2 trạng thái so sánh Forward/Viterbi với enumerate đường đi nếu thuận tiện.

### R5 – Repo HMM ở slide 17 (ưu tiên cao)

URL đúng: `https://github.com/tunghia1890/101_HMMSpeechRecognition`.

1. Tìm bản đã có trong workspace. Nếu chưa có, thử truy cập/clone bằng git nếu môi trường cho phép, lưu commit hash, license, README. ChatGPT chưa truy xuất được repo từ URL; không khẳng định repo đã bị xóa.
2. Đọc code trước khi chạy, kiểm tra dependency và dữ liệu, không chạy code chưa kiểm tra có thao tác mạng/credential/ghi đè dữ liệu. Tạo môi trường riêng. Giữ nguyên snapshot upstream, mọi patch lưu diff riêng. Xác định backend có phải `GMMHMM` hay GaussianHMM, topology, score, MFCC, split, labels, seed, microphone/offline entrypoint.
3. Thử chạy đúng demo offline trước (slide nêu 167 train, 84 test, 3 nhãn “có thể”, “không”, “nhưng”); xuất log, metric/confusion nếu data gốc có. Không tự nhận đạt 98% dựa vào slide ghi 0.98 %. Kiểm tra split người nói nếu metadata có. Không cần demo microphone trong Phase 00.
4. Nếu không chạy được, phân loại thiếu repo, dữ liệu, dependency hoặc lỗi code. Sau khi ghi nhận, dùng một smoke test thay thế GMM-HMM trên vài chuỗi train có đủ frame hoặc toy synthetic, không gắn nhãn reproduced. Kiểm tra 1 mixture vs 2–3; nhiều utterance phải truyền `lengths` hoặc xử lý độc lập, không nối chuỗi tạo transition giả. Kiểm tra `startprob_`, `transmat_`, covariance, log likelihood, decoding, save/load. Không xây hệ thống full BT3/4, không grid search 27 cấu hình trong phase này.
5. Benchmark nhỏ trên train-only: runtime mỗi lần fit cho một lớp và một cấu hình đơn giản; nếu data BT4 đủ, thử một lớp có đủ mẫu. Ghi máy, số frame, số iteration, runtime; ước tính khối lượng full CV và điều kiện dừng cho phase sau, không đưa thời gian ước tính thành số đo.

Deliverable: `preflight/reference_runs.md`, `preflight/reference_code/` (nếu giấy phép cho phép; nếu không, ghi lệnh và patch cục bộ), `preflight/logs/`, `preflight/figures/`. Mỗi run phải có source, input, command, status, output path, lỗi/patch. Một lần chạy lab trên synthetic không được coi là tái lập thí nghiệm của tác giả.

## 4. Giao thức dự kiến cho giai đoạn chính (chưa khóa)

| Bài | Baseline bám đề | Nhánh mở rộng ứng viên (chỉ chọn bằng train/validation) |
|---|---|---|
| BT1 | Trim speech/silence; 1/3 giữa; average FFT theo frame rồi speaker; 5 template; Euclidean; N_FFT 512/1024/2048 | Noise-floor trim; log magnitude hoặc L2-normalization; chọn vùng ổn định bằng spectral flux; formant chỉ để giải thích hoặc nhánh riêng |
| BT2 | MFCC13, 5 mean template (K=1); K-means riêng từng vowel trên toàn bộ frame ổn định của train; K=2..5; utterance mean so 5K centroid Euclidean | Scaling fit train; soft minimum hoặc frame-wise centroid scoring; GMM class conditional là cầu nối bổ sung, không thay baseline |
| BT3 | GMM-HMM một model/lớp, MFCC 13/26/39; 3/4/5 state; 1/2/3 mixture; 27 cấu hình; group CV và refit | Diagonal covariance, floor, khởi tạo theo đoạn thời gian, topology left-right; so sánh full vowel và middle-third nếu đề không rõ; thêm robustness/visualization |
| BT4 | 52 HMM từ, MFCC39, toàn đoạn speech, nStates khảo sát (ứng viên 3–7), mixtures 1..3; group CV và refit | Tone-aware score/feature riêng, word-dependent states từ độ dài/âm vị nếu có; confidence margin để cảnh báo, không làm sai closed-set output |

Chọn baseline FFT N điểm đúng yêu cầu: nếu dùng full FFT magnitude, vector có đúng N điểm nhưng phổ đối xứng; nếu khảo sát rFFT thì ghi rõ N/2+1 chiều, không gọi là vector N chiều. Cố định độ dài frame khi so N_FFT; không tự chuyển 512 thành 257 mà không giải thích. BT2 lưu 5 vector mean trên một đồ thị, cộng plot K centroid/class ở nhánh K>1. BT3/4 xuất log-likelihood theo vòng lặp từng model, trạng thái hội tụ và confusion matrix. Với word, đồ thị 52 đường hội tụ có thể lưu đầy đủ và trình bày nhóm chọn trước/heatmap trong báo cáo. Cấu hình chính thức BT3/4 chọn bằng grouped validation, không dựa vào test. BT1/2 đề yêu cầu bảng test cho các N/K và confusion của cấu hình test tốt nhất; lưu đầy đủ đúng đề nhưng tách khỏi kết quả cấu hình chọn bằng validation, không điều chỉnh tiếp sau khi thấy test.

Giữ một fold mapping theo speaker dùng chung BT1–3 (dự kiến GroupKFold 5 nếu đủ), riêng BT4 group theo speaker. Tất cả fit (scaling, threshold calibration, K-means, GMM-HMM) chỉ trên train của fold, kể cả augmentation; không fit bằng validation/test. Mọi ngưỡng/variant và metric chính khóa trước khi chạy official test. Accuracy chính là số đúng / số mẫu; bổ sung macro-F1, recall từng lớp, runtime, số trường hợp fail. Không loại file khó âm thầm. Giữ predictions/true labels, seed, fold, config, command. Có thể kiểm thử nhiễu SNR 20/10/0 dB trên train-validation riêng (noise seed cố định, cùng perturbation cho các phương pháp, speech RMS làm reference, không dùng noise test để tune); đây là thí nghiệm phụ, không thay clean-test accuracy.

## 5. Báo cáo tổng hợp cần trả cho người dùng

Tạo `preflight/PHASE_00_REPORT.md` (tự chứa thông tin để gửi lại ChatGPT, không buộc gửi toàn repo), theo cấu trúc:

1. Executive summary: trạng thái từng mục, blockers, quyết định cần chốt.
2. Đề thi: checklist 4 BT, bất nhất, quy ước cần làm rõ.
3. Workspace: repo path (tương đối), tree tóm tắt, môi trường, dependency, nguồn có sẵn, URL/commit repo demo nếu truy cập được.
4. Dữ liệu: bảng số file/speaker/label/sr; duration và frame train; integrity test; schema TextLabels, 5–10 ví dụ filename đã ẩn thông tin cá nhân; lỗi và cách khắc phục đề xuất. Không ghi nhãn đoán là thật.
5. Reproduction: R1–R5 status, command, cấu hình, sample input, kết quả đo/ảnh, lỗi, patch. Phân biệt dữ liệu gốc/thay thế/synthetic.
6. Feasibility: runtime fit mẫu, số frame/state dự kiến, giới hạn tài nguyên, nguy cơ GMM/HMM overfit, các phương án baseline khả thi.
7. Khuyến nghị: 1–2 lựa chọn mạnh nhất cho mỗi BT có lý do dựa vào quan sát train; phương án fallback; không thực hiện thử nghiệm chính thức.
8. Danh sách artifact path, test logs, command tái lập. Nếu có mục BLOCKED ghi yêu cầu cung cấp cụ thể.

Tạo thêm `preflight/phase00_status.json` với `dataset_status`, `reference_run_status`, `blockers`, `recommended_next_actions`. Kiểm tra mọi file tham chiếu trong report tồn tại và metric khớp raw logs. Nếu có lỗi, sửa một lần có mục tiêu, chạy lại kiểm tra liên quan, không lặp kiểm thử vô hạn. Kết thúc phase sau khi đã có báo cáo đầy đủ kể cả nếu thiếu dataset. Không báo thành công khi chưa chạy được.

## 6. Cổng quyết định trước Phase 01

- Có train vowel thực tế và mapping speaker/label đủ tin cậy; test integrity không có overlap chưa xử lý.
- Có hoặc xác định chính xác cách lấy train word, TextLabels và schema. Nếu thiếu, BT1–3 vẫn có thể tiến hành độc lập sau khi chốt riêng.
- Có kết quả R1–R5 hoặc blocker rõ ràng, môi trường Python có thể chạy smoke test GMM-HMM.
- Có đề xuất train-only fold, kích thước chuỗi, time budget, các biến thể có thể kiểm chứng.
- Người dùng xác nhận yêu cầu bổ sung từ Teams (quyền GitHub, quy ước nộp, format test) nếu chưa có.

Chỉ sau khi nhận được báo cáo Phase 00 mới khóa `MASTER_EXPERIMENT_PLAN.md` với ma trận chạy, cấu hình, milestone, tiêu chí nghiệm thu và chiến lược trình bày báo cáo 20 trang. Không chờ tập test BT4 mới bắt đầu training; chỉ cần biết format train/nhãn và chuẩn bị parser độc lập.
