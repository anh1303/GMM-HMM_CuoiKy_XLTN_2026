# MASTER EXPERIMENT PLAN — XLTN cuối kỳ

> **Cập nhật phân công 01/12/2026:** Chủ workspace phát triển BT1–BT2 theo [BT1_BT2_RESEARCH_PLAN.md](BT1_BT2_RESEARCH_PLAN.md). Teammate phụ trách BT3–BT4; các phần HMM dưới đây giữ làm tham chiếu lịch sử/tích hợp, không là lệnh tiếp tục tối ưu HMM cho chủ workspace. Phase00/01 accepted; StageA BT1/BT2 đã có và được reuse. Xem [handoff](../reports/handoff/BT3_BT4_HANDOFF.md) và [CONTRIBUTIONS.md](../CONTRIBUTIONS.md).

**Version:** 1.0 — 01/12/2026 | **Workspace dự kiến:** `XLTN/CuoiKy` | **Đích:** hoàn thành BT1–BT4 trước hạn 20:00 11/12/2026 (link khóa sau 5 phút).  
**Trạng thái:** READY FOR DEVELOPMENT; BLOCKED FOR OFFICIAL VOWEL TEST/FINAL PROTOCOL SIGN-OFF.  
**Đối tượng thực thi:** Codex. Đây là kế hoạch triển khai, không phải báo cáo kết quả. Mọi tham số chưa đo là lựa chọn thiết kế ban đầu hoặc ứng viên; không tự biến chúng thành kết quả đã đạt.

## 0. Mệnh lệnh thực thi và nguồn sự thật

Đọc trước `preflight/PHASE_00_REPORT.md`, `preflight/phase00_status.json`, `preflight/README.md`, `preflight/source_inventory.md`, `preflight/source_extracts/exam_current.txt`, DOCX đề thi cập nhật (7 trang; BT4 có Drive và yêu cầu tương tự BT3), các manifest và log tham chiếu. Tìm đường dẫn thật nếu workspace khác; không tự tạo dữ liệu để thay thế. Báo cáo Phase 00 là nguồn cho các số liệu dưới đây, không phải xác minh độc lập của người lập plan. Kiểm tra nhanh git status và manifest/artifact cần dùng, không lặp audit toàn bộ nếu dữ liệu không đổi. Giữ raw data, upstream snapshot, log lỗi và split cũ bất biến.

Thứ tự ưu tiên: P0 = yêu cầu đề + correctness + reproducibility; P1 = cải tiến có giả thuyết rõ và benchmark đối chứng; P2 = chỉ khi P0/P1 xong, có tín hiệu trên validation; P3 = không làm trong phạm vi hiện tại. Không dùng Whisper, pretrained neural ASR, diarization hoặc UI nặng thay thế bài thi. Không yêu cầu đạt một accuracy định trước, không bịa số. Không tự push nếu chưa được người dùng cho phép; ghi commit nhỏ có ý nghĩa khi được giao quyền, để đáp ứng theo vết Github; không công khai raw audio/tên người, upstream không có LICENSE, không commit file mô hình upstream/pickle lạ. Tuân thủ Teams sau khi người dùng cung cấp.

### 0.1. Traceability đề thi

| ID | Yêu cầu bắt buộc / sản phẩm | Thực hiện |
|---|---|---|
| BT1 20% | Speech/silence, middle-third; 5 FFT templates từ trung bình frame rồi người nói; Euclidean; 512/1024/2048; 5 vector cùng đồ thị; prediction đúng/sai, bảng test từng N, confusion test-best | Phase 02 |
| BT2 30% | MFCC13; 5 mean templates; K2/3/4/5 trên mọi stable frame theo lớp; query mean so 5K Euclidean (tự cài so khớp); plot 5 vector, bảng K, prediction và confusion test-best | Phase 03 |
| BT3 20% | 27 cấu hình 13/26/39 × 3/4/5 states × 1/2/3 mix trên val/CV; LL histories mỗi lớp; refit toàn train; test accuracy, prediction, confusion | Phase 04 |
| BT4 30% | 52 GMM-HMM, MFCC39 cố định, states khảo sát một dải có căn cứ, mix 1–3; CV, refit, LL như BT3; test vào đầu buổi thi; dự đoán, accuracy và confusion | Phase 05 |
| Nộp | PDF ≤20 trang, slide PDF, GitHub theo Teams; 20 phút cho 4 bài, step-by-step + hình/số liệu, KHÔNG báo cáo lý thuyết; sẵn sàng demo nếu GV yêu cầu | Phase 07–08 |

Nguồn: DOCX cập nhật trang 1–7. Giữ đúng baseline dù variant tốt hơn. BT2 K-means gọi là phần nâng cao nhưng làm đủ để nhắm điểm tối đa. Không đồng nhất test-best BT1/2 với model được chọn bằng CV; xem §2.

### 0.2. Dữ liệu và quyết định còn mở

| Tập | Thực tế Phase 00 | Chính sách |
|---|---|---|
| Vowel train | 140 WAV, 28 mã speaker × 5 | Dùng tạm cho development; chưa khóa split chính thức |
| Vowel test | 70 WAV, 14 mã speaker | Chỉ integrity; sealed cho đến xác nhận |
| Word train | 1040 WAV, 20 speaker A–T × 52 | Đủ để làm BT4 ngay |
| Word test | GV cung cấp đầu buổi thi | Không tìm/tải trước, không tự nhận có kết quả official |
| Upstream demo | 251 WAV; split 167/84, 3 lớp | Dùng reproduction riêng, không trộn dữ liệu bài thi |

Tất cả WAV bài thi đã audit mono 16 kHz PCM16. Nguồn vowel: `Data/Dataset_vowels/NguyenAmHuanLuyen-16k/<speaker>/<a|e|i|o|u>.wav` và `NguyenAmKiemThu-16k`. Word: `preflight/downloads/words/train/<A..T>/<speaker><index>.wav`, `preflight/downloads/words/TextLabels.docx`. Không giả định đường dẫn trên máy khác. TextLabels là bảng 4 cặp code/từ mỗi hàng; join số suffix filename với VC001..VC052, không dùng thứ tự ô. Unicode NFC, code là khóa ổn định. VC052 “Thổ địa” có hai âm tiết. Không suy giới tính/danh tính từ mã speaker. Giữ `train_word_0691` (clipping nhẹ) và mọi outlier; gắn cờ thay vì loại vì khó.

**B01 — split 140/70 vs 105/105:** đề ghi 21/21 người, dữ liệu thật 28/14. Hỏi GV dùng bản nào; lưu xác nhận vào `reports/phase01/decisions.md`. Trước xác nhận cho phép Phase 01–05 train-only CV trên 140 train với namespace `vowel_provisional`, không official test, không chuyển 7 người giữa tập. Nếu GV xác nhận dùng hiện trạng, khóa manifest/folds hiện có. Nếu có split mới, version dữ liệu, kiểm tra overlap theo speaker/hash, làm lại folds, tuning/refit BT1–3 trên split chính thức, tuyệt đối không chuyển mẫu từng file ngẫu nhiên hoặc tận dụng test đã xem; chỉ tái chạy phần bị ảnh hưởng. Nếu dữ liệu từng dùng development trở thành test, ghi contamination và xin holdout thích hợp. BT4 độc lập, không chờ B01.

**B02 — lab gốc thiếu input/MATLAB:** chấp nhận Python port đã chạy; không mất thời gian săn WAV cũ/cài MATLAB trừ khi GV yêu cầu. R1/R2 original BLOCKED; R4 synthetic + numeric check, R5 untouched FAIL, patched PASS (83/84). Bảo toàn sự phân biệt này.

**B03 — biên và nhãn:** review nhanh train-only 15+15 file khó do preflight chọn, thêm 5+5 file thường chọn seed cố định (bao phủ lớp/speaker nếu có thể). Người dùng nghe và đánh dấu khoảng speech start/end gần đúng, kiểm tra tối thiểu 8 code từ (gồm VC001,008,015,033,035,038,052 và 1 code khác) trên nhiều speaker nếu khả thi. Không tự gán nhãn bằng máy rồi gọi GT. Nếu chưa có người review, Codex vẫn làm detector benchmark theo proxy và CV, ghi `manual_review_pending`; không claim sai số biên/voicing, không loại mẫu hoặc sửa transcript chỉ từ dự đoán. Nếu phát hiện nhãn nghi ngờ, giữ nguyên tới khi xác nhận, ghi log.

**B04 — Teams:** hỏi người dùng quyền/repo/format submission; không chặn phát triển. Trước release xác minh yêu cầu GitHub và format test. Không để credentials hay audio thô lên public repo.

## 1. Kiến trúc và artifact contract

Tận dụng preflight, không viết lại mọi thứ. Cấu trúc gợi ý, điều chỉnh theo workspace nhưng ghi rõ trong README:

```
preflight/                     # immutable evidence Phase 00
src/xltn/
  data.py                      # manifests, parser, validation, grouped split
  dsp.py                       # frame, STE, MA, ZCR, spectrum
  segmentation.py              # baseline/adaptive, original timestamps
  features.py                  # FFT/MFCC/delta/normalization
  templates.py                 # BT1/BT2 + distances
  acoustic.py                  # GMM-HMM fit/score/Viterbi diagnostics
  evaluation.py                # CV, metrics, confusion, aggregation
  robustness.py                # deterministic perturbations
  cli.py                       # fit/eval/predict/run experiments
configs/                       # yaml/json baseline, selected, variants
scripts/                       # runners, export report, exam launcher
tests/                        # unit/smoke/integration (không trộn test data thật)
experiments/<task>/<run_id>/   # metrics/predictions/config/fold_logs/figures
models/<task>/<version>/       # final bundle + checksums + label map
reports/                       # decisions, phase reports, final evidence index
plan/MASTER_EXPERIMENT_PLAN.md
```

Mỗi run lưu: dataset manifest hash/split hash, code commit hoặc diff hash, env/version, config resolved, seed, timestamp, fold IDs, input/output shapes, runtime (feature/train/inference riêng), status/error, model version, prediction CSV. Prediction schema: `file_id,speaker_id,true_label_id,pred_label_id,correct,score_top1,score_top2,margin,fold_id,run_id,status,error`; không có nhãn thì `true_label_id,correct` trống và không xuất accuracy giả. Dữ liệu speaker/path không xuất public nếu chưa rà quyền. Confusion raw counts, rows=true, cols=pred, thứ tự cố định; nếu có lỗi kỹ thuật dùng FAIL column riêng hoặc bảng bổ sung, không bỏ mẫu khỏi denominator. Artifacts PNG/SVG/PDF (vector khi khả thi), CSV machine-readable, JSON metadata. Cố định plot style chuyên nghiệp, trục/đơn vị và legend, tiếng Việt hỗ trợ Unicode.

CLI đề xuất (Codex triển khai và README xác nhận lệnh thực sự chạy): `python -m xltn.cli audit`, `cv --task bt1 --config ...`, `fit --task bt4 --config ...`, `predict --task bt4 --bundle ... --input ... --output ...`, `evaluate --predictions ...`, `export --task ...`. Không hard-code máy cá nhân. Cấu hình theo task, cache key bao gồm manifest/content hash, segmentation params, feature params, phiên bản code; cache raw features deterministic có thể dùng giữa folds; mọi learned transforms chỉ cache theo fold train.

Môi trường Phase 00: Python3.11.7, NumPy2.4.4, SciPy1.17.1, scikit-learn1.8.0, hmmlearn0.3.3, librosa0.11.0, soundfile0.14.0, matplotlib3.10.8. Kiểm tra lại version thực, lock/pin environment tối thiểu; không đổi package hệ thống. CPU-first, seed chính 42, BLAS threads 1 để benchmark; parallel độc lập fold/config có giới hạn sau pilot, không oversubscribe. Không buộc GPU. `preflight/.venv` có system-site-packages nên freeze hiện có chưa chắc portable; xuất lock tối thiểu, thử import/CLI clean environment khi release.

## 2. Protocol thống nhất: speaker-independent evaluation

### 2.1. Split và lựa chọn mô hình

- GroupKFold 5 folds cố định theo speaker ID; vowel provisional 28 người: 6/6/6/5/5 speaker val (30/30/30/25/25 file); word 20 người: 4 speaker ×52 =208 val mỗi fold. Dùng mapping preflight nếu thỏa toàn coverage/disjoint; ghi CSV và hash. Nếu metadata người thật không được xác thực, mô tả là độc lập theo mã speaker, không khẳng định tuyệt đối.
- Fit threshold data-dependent cross-utterance, scaler, KMeans, GMM/HMM, topology rules, augmentation, score calibration chỉ từ fold train. Tính noise floor hoặc normalize gain trên từng utterance độc lập được phép nếu cùng rule đã khóa, không lấy thống kê toàn validation/test. Không fit transform trên toàn dataset rồi chia fold. Không dùng test để điều chỉnh tham số, kể cả nghe hoặc phân tích lỗi trước khi khóa.
- Mọi config so trên cùng folds, cùng sample IDs và corruption seeds. Primary = pooled out-of-fold (OOF) accuracy tính trên từng utterance; báo fold mean ± sample SD, macro-F1, per-class recall, failure rate, train/inference time. Không tính frame accuracy thay utterance. Khi accuracy bằng nhau (số mẫu đúng bằng nhau), chọn failure thấp hơn, macro-F1 cao hơn, mô hình đơn giản hơn, runtime thấp hơn theo thứ tự; rule cố định trước. Không coi standard deviation giữa 5 fold là CI độc lập.
- CV dùng để chọn config và variant; OOF được dùng lại để chọn không phải ước lượng độc lập unbiased. Không gọi kết quả chênh CV là chứng minh generalization. So sánh paired per-utterance/per-speaker, bootstrap theo speaker nếu cần (2000 draws seed42, mô tả exploratory nếu trên CV đã chọn), không giả định mọi file độc lập. Không bắt buộc nested CV với ngân sách bài thi.
- Khi đã khóa một baseline winner và proposed winner mỗi bài, refit bằng toàn bộ train đã được xác nhận (scaler, templates, model params). Lưu signed-off config/hash; không xem official test rồi quay lại sửa để tăng accuracy. BT1/2 đề yêu cầu bảng test của toàn bộ 3 N/4 K và confusion test-best: khóa toàn bộ các baseline configs, train và run chung trong một batch sau xác nhận; báo cả `CV-selected` và `test-best (descriptive, as required)` riêng, test-best không trở thành lựa chọn mới. BT3/4 chỉ test model đã chọn (và baseline đối chứng đã pre-register nếu cần); không chạy grid trên test. Nếu lỗi parser/infrastructure sau khóa, sửa tối thiểu, ghi lý do và run version, không đổi thuật toán dựa vào lỗi nhận dạng.
- Word test không có hiện tại. Rehearsal bằng fold validation (mô hình fit phần train tương ứng, không lấy fold đã train) hoặc sample không gắn nhãn chỉ kiểm CLI, không gắn nhãn official. Tất cả 52 labels phải có trong mỗi model set/fold train.

### 2.2. Runtime budget và chống chạy lan man

Phase 00 đo fit một lớp: vowel /a/ 0.085–0.292 s (8–20 iter, D13/S3); word VC001 0.113–0.170 s (12–15 iter, D39/S3, sau recovery). Không ngoại suy như thời gian đảm bảo. BT3 27×5×5 =675 fits; BT4 15×5×52 =3900 fits; chưa tính variants/retry/refit. Pilot 1 fold với cấu hình nhẹ (3,1), nặng (max states,3) của mỗi task, các lớp đủ cả; ghi peak memory, số iter, time distribution, failures; dùng run có config trùng grid làm kết quả luôn, không chạy lại. Sau pilot tính budget từ observed cost, tối đa 50 EM iterations mặc định, thử cap100 chỉ cho selected/candidate còn tăng objective nếu cần. Tol chuẩn §6. Giữ checkpoint/resume theo fold/config, không rerun kết quả PASS vì thay plot. Nếu tốn quá mức, bỏ P2 trước, rồi thu nhỏ variant; giữ đủ ma trận bắt buộc hoặc ghi rõ ô FAIL/NOT_RUN và lý do, không lén giảm phạm vi. Một retry có mục tiêu cho lỗi số; sau đó đánh FAIL, tiếp tục config khác.

## 3. Phase 01 — Shared DSP + segmentation (P0/P1)

### 3.1. Feature convention cần khóa trước grid

Tận dụng preflight đã kiểm chứng: mono float64 16k, DC removal; frame30ms=480, hop10ms=160, Hamming symmetric, complete frames, no center/no padding (trừ short fallback explicit). STE = mean(windowed²), MA = mean(abs(windowed)), ZCR = count hoặc rate với định nghĩa rõ, thống nhất thang ngưỡng. Không thay sample rate nếu đã 16k; test khác sr/channels xử lý theo contract có log (downmix/resample anti-alias nếu được bật), không âm thầm bỏ file.

FFT baseline: abs(fft(frame,N)) N điểm đầy đủ, không complex Euclidean; cùng L=480, không đổi window/hop khi N=512/1024/2048. Vì đối xứng có thể plot nửa dương kèm Nyquist để dễ đọc, classifier vẫn N chiều. Ghi rõ magnitude vs power, đơn vị biên độ, không nói zero padding làm tăng resolution vật lý. Nếu GV yêu cầu one-sided, ghi chiều thực N/2+1 và cập nhật contract trước test.

MFCC baseline: pre-emphasis .97 liên tục trên waveform trước framing; Hamming480/hop160, NFFT512, power |FFT|² (không chia N), mel26 HTK continuous triangles 0–8000Hz no area norm, ln floor1e-12, DCT-II ortho, c0 included. D13 = static; D26 = static + delta; D39 = static + delta + delta2. Dùng librosa mel/DCT qua custom power spectrum như preflight (BT2 yêu cầu thư viện), không gọi `librosa.feature.mfcc` mặc định rồi tuyên bố tương đương. Delta Savitzky–Golay width9 mode nearest order1/2; kiểm soát T ngắn, không concat qua utterance; tính delta trên chuỗi full speech rồi slice middle nếu chọn middle để giảm edge artifact, ghi convention. Giữ một bản baseline không normalization BT1/2; HMM dùng scaler chung fold train (§6). Không CMVN per utterance trước mean-template (triệt tiêu mean). Nếu thay convention, version và fit lại toàn bộ config liên quan.

### 3.2. Segmentation baseline vs proposed

D0 (baseline): tái dùng STE-based speech/silence heuristic Phase00: threshold dB=max(p10(STE_dB)+6, peak(STE_dB)-35); lấy span đầu-cuối active, không nối bỏ gap ở giữa. Ghi rõ đây là một triển khai theo ý tưởng short-time energy chương 6 chứ không khẳng định đúng duy nhất công thức GV. Lưu lab VUS port R1 riêng làm evidence.

D1 (proposed): adaptive noise floor + hysteresis + min-run + padding. Ứng viên ban đầu high=max(p10+6, peak-35), low=high-3dB; start khi ≥3 consecutive high frames, extend biên trong low threshold (state machine hoặc active islands), bỏ spike đơn lẻ ở rìa; không xóa pause giữa first/last run. Vowel margin 10–30ms, word margin 30–60ms để bảo vệ consonants; word dùng low-energy continuity/ZCR như guard tùy review, không lấy ZCR cao đơn độc làm speech. Với samples không có run hoặc crop quá ngắn: log fallback D0, nếu vẫn fail dùng full audio có flag theo rule frozen; không âm thầm loại mẫu. All-zero/invalid explicit FAIL. Định nghĩa frame-time và biên sample half-open; crop giữ timestamp gốc; không clip speech content thủ công từng file trong pipeline.

D2 (P1 vowel only): chọn stable region tự động theo spectral flux thay middle-third, nhưng giữ baseline middle-third bắt buộc. Tính L2-normalized magnitude spectrum (N=512), flux ||z_t-z_{t-1}||₂; xét cửa sổ liên tục nằm trong speech crop, có length bằng số frame middle-third để đối chứng; score median flux + penalty inactive fraction. Chỉ xét vùng đủ hoạt động theo frozen detector (ví dụ ≥80%), chọn flux nhỏ nhất, tie sớm nhất; fallback middle-third nếu không đủ. Không dùng nhãn nguyên âm để chọn region, không lấy vùng cực ngắn để làm đẹp score. Ứng viên window ratio 1/3 hoặc 1/2 chỉ nếu cần sau ablation; không grid thêm lớn.

**Căn cứ:** Phase00 median silence_ratio_est vowel 62.75%, word 71.67%; 16/140 middle có active fraction <0.5; RMS vowel max/min ~17; median frame counts raw/trim/middle vowel 134/104/33; word raw/trim 167/55.5. Đây là proxy, không phải GT.

### 3.3. Thí nghiệm/acceptance

- Unit: sine1000 Hz FFT peak, frame counts 480/160, short/silence/noisy signals finite, DC/gain known, start/end valid; MFCC shared spectrum parity và delta shapes (tận dụng kiểm chứng Phase00); không test lại toàn bộ port nếu không đổi.
- Train-only review samples §0.2: waveform, STE/threshold, ZCR, spectrogram, D0/D1 boundaries, middle vs D2, original-time labels. Nếu có annotation thật, báo median absolute onset/offset error và IoU trên tập review (biased hard cases, không đại diện toàn tập); không có thì báo proxy active fraction, span length, fallback counts, manual qualitative status.
- Chốt D1 default params từ review/train folds. Tuning tối đa 2 lựa chọn high/low/pad theo downstream CV nếu review không rõ; không search nhiều threshold × toàn HMM grid. D1 chỉ được dùng làm proposed nếu đánh giá tốt; D0 baseline giữ nguyên. D2 chỉ vowel. Xuất `reports/phase01/PHASE_01_REPORT.md`, `configs/dsp_baseline.json`, `configs/dsp_candidates.json`, figures, cache manifest, tests output. Gate: chạy deterministic trên tất cả train, không mất file, labels intact, mọi fallback đếm được. Human review pending không chặn code/CV nhưng ghi rõ.

## 4. Phase 02 — BT1 FFT template recognition

### 4.1. Bắt buộc

Mỗi utterance dùng D0 speech, 1/3 giữa, FFT từng frame, trung bình frame → vector utterance; mỗi lớp trung bình các vector của speaker (mỗi người cùng trọng số; nếu có nhiều file cùng speaker/label lấy trung bình speaker trước). 5 templates; query xử lý y hệt; tự cài Euclidean (NumPy), argmin theo label order. Chạy N512/1024/2048 đầy đủ trên grouped CV. Lưu templates raw và plot 5 curves cùng trục, x-axis Hz; distances top-k, predictions, confusion (raw counts + highlight max diagonal/off-diagonal, tie ghi rõ). Refit cả 3 baseline theo §2 để xuất bảng test đúng đề; plot cho N đã khóa và N test-best nếu khác.

### 4.2. Cải tiến (P1, giới hạn ngân sách)

Giữ N được chọn từ baseline CV để so ablation; không sweep lại cả N với mọi variant. E1=D1 + middle; E2=D0 + L2 spectrum per-frame (eps guard, cả train/query giống nhau); E3=D0 + log1p magnitude với scale cố định hoặc fit train-only (ghi định nghĩa); E4=D0 + D2; E5 kết hợp E1/E2/E3/E4 có hiệu quả (chọn một normalization, không kết hợp log/L2 tùy tiện). Nếu E4 cần D1 thì báo E1→E1+D2 là contrast bổ sung. Thử tối đa một recheck N lân cận trên proposed winner nếu budget dư. Mỗi contrast thay đúng thành phần; so cùng folds; lưu no-improvement. Chọn baseline fallback nếu không gain. Kết quả CV selected có thể khác test best.

**Hypothesis:** gain biến thiên lớn gây sai Euclidean raw; normalization giảm nhạy gain; stable region giảm frame chuyển tiếp/nhiễu. Test bằng OOF và stress §8, không khẳng định trước. Artifact `bt1_cv.csv`, `bt1_ablation.csv`, template plot, confusion, example correct/error spectra, `PHASE_02_REPORT.md`. Gate: mandatory N grid done, baseline/proposed config selected or rejected with reason, unit distance check và refit-ready; no official test chưa xác nhận B01.

## 5. Phase 03 — BT2 MFCC + K-means

### 5.1. Bắt buộc

D0+middle và MFCC13 khóa ở §3. K1: mean frame → utterance → speaker → class, 5 templates. K2–5: KMeans riêng mỗi label trên **tất cả MFCC frame stable thuộc fold train**, không cluster vector trung bình của 28/21 người; `n_init=10`, seed42, max_iter300, Euclidean. Query mean-vector so 5K centroids, lấy argmin; tự cài distance matching. Lưu counts, inertia, centers, plot 5 K1 templates cùng trục (coefficient index 0..12) và multi-centroid plots riêng cho K-selected. CV K1–5, refit cả K2–5 cho bảng test bắt buộc; K1 là đối chứng bổ sung. Không tự gán cluster thành giới tính/chất giọng nếu thiếu metadata.

### 5.2. Điểm nhấn: frame-wise multi-prototype matching

Ablation tại K baseline winner trong 2..5 (và K1 đối chứng):
- E1: thay detector/region bằng winner BT1 (không copy conclusion nếu MFCC không cải thiện); chỉ thay một thành phần mỗi lần nếu cần.
- E2: StandardScaler chung fit trên tất cả stable frames fold train, transform cả train/query; tránh triệt mean; same scaler mọi lớp. Có thể test bỏ c0 như auxiliary nhưng không thay D13 bắt buộc; P2.
- E3: frame-wise score `S_c = mean_t min_k ||x_t - mu_ck||²` thay query mean matching. Cùng centers/features/regions, lower is better. Nó giữ thông tin phân bố frame (không giữ thứ tự thời gian); giải thích đúng.
- E4 (P2): KMeans sample weight 1/T_utterance (mỗi utterance ngang nhau) đối chứng unweighted để giảm long-utterance bias; không thay baseline. Nếu frame-wise gain không rõ, soft-min/GMM classifier optional, không cần triển khai cả hai.
- Combined winner: tối đa 1–2 kết hợp E1/E2/E3, chọn bằng rule §2; không tăng K vô hạn. Nếu P1 không tăng accuracy, trình bày bài học, giữ baseline.

Xuất `bt2_cv.csv`, `bt2_ablation.csv`, centers, cluster occupancy, 5 mean plot, PCA minh họa (PCA fit fold train nếu vẽ val; không sử dụng PCA cho classifier mặc định), example frame-wise distances, `PHASE_03_REPORT.md`. Gate: mandatory K1–5, no leakage, finite, refit-ready.

## 6. Phase 04 — BT3 GMM-HMM vowel recognition

### 6.1. Model contract và nguồn

R5 upstream dùng GaussianHMM (9 states, 36D), không phải GMM-HMM yêu cầu đề. Phase00 đã vá positional librosa API và lỗi dùng `*_prior` làm transition initialization; 83/84 trên upstream demo. Giữ reproduction report, không tái chạy nếu không sửa upstream. Dựa vào Rabiner 1989 (ba bài toán, continuous observation mixtures, left-right), MML chương11 (EM), slide HMM, CITA 2017 và luận văn HTK; triển khai `hmmlearn.hmm.GMMHMM` hoặc adapter tương đương có mixture thật, diag covariance, một HMM/lớp. M=1 vẫn là GMM-HMM đặc biệt. Không dùng GaussianHMM cho M>1.

Start probability state0=1; topology self/next, final absorbing; init A rows self=.6 next=.4 (final=1), giữ mask khi cập nhật, normalize hàng hợp lệ; train A cùng GMM nếu khả thi, không tạo transition qua utterance (`lengths` mọi fit/score batches). Baseline likelihood dùng forward `log p(X|lambda)` sum over final states theo backend, không nhầm Viterbi path max với likelihood; explicit topology/end-state conventions, Viterbi chỉ visualization. Score per frame `ll/T` để báo comparability theo duration, argmax không đổi cho cùng utterance nếu T chung mọi model; không tuyên bố length normalization làm tăng closed-set accuracy tự thân. Uniform class prior do balanced dataset; tie fixed label order. Scaler chung fit trên fold train frames của mọi lớp, không fit riêng class rồi so densities trong không gian khác nhau; mọi transforms consistent. Không per-class likelihood rescaling tùy tiện.

### 6.2. Reliable initialization / regularization

Temporal uniform segmentation: chia từng chuỗi thành S bins, gom frames cùng bin của class, init GMM within-state KMeans hoặc mean/var M1, weights từ counts (floor), variance floor từ standardized space. Dùng explicit startprob_/transmat_/means_/covars_/weights_ và tránh backend reinit (`init_params` phù hợp); kiểm tra shape, finite, stochastic, diagonal >0. `params` cập nhật stmcw với start fixed/mask; có thể giữ start/transition fixed ở pilot nếu cần, ghi config, không silently thay thuật toán. Recovery tham khảo Phase00: `variance_floor=.001`, `weights_prior=1.01`, `means_weight=.001`, `covars_prior=0`, `covars_weight=.01` (kiểm shape semantics backend). Constructor `min_covar` không đủ đảm bảo floor sau M-step; nếu cần subclass/adapter M-step clamp và re-normalize, ghi patch, không giả vờ pure EM. Priors/regularization có thể khiến data LL giảm; log cả data LL và penalized objective nếu thực sự tính được, không bịa objective. Nếu không có MAP objective, nói rõ chỉ theo dõi data LL/relative progress; không gọi LL decrease là proof of convergence.

Mỗi iter lưu LL tổng và LL/frame (tính trên train sequences, cùng samples), min/mean covariance, weights, state occupancy và mixture effective posterior occupancy nếu backend expose hoặc tính responsibility có điều kiện state; không đánh đồng nominal support với actual. Log monitor history trước/ sau updates đúng alignment; cap50; default target delta LL/frame <=1e-4 trong 3 iter liên tiếp nếu nonnegative within numerical tolerance (ví dụ 1e-8 per frame). Với MAP giảm nhẹ không dùng tiêu chí pure EM; custom criterion có thể dùng abs delta và parameter stability ghi tên `stable`, không gọi ML-converged. Nếu chỉ dùng native monitor, báo tol total và reason riêng, cap != convergence. Diagnostic final finite score all train+val, occupancy min, weights sum, allowed transitions, save/load score within tolerance. Warning khi effective frames/component thấp hơn D hoặc posterior fraction quá nhỏ; flag collapse khi near-zero (ví dụ <1 effective frame) hoặc invalid, không hard drop thành phần vì thấp nếu vẫn valid. Một deterministic retry (same intended S/M/D; temporal init + regularization stronger, ghi trial) khi NaN/collapse; nếu vẫn lỗi, config/fold FAIL. Không thay 3 mixture thành 1 rồi báo là 3. Không bỏ lớp hoặc file để inflate.

### 6.3. Experiment matrix

- Pilot D13,S3,M1 và D39,S5,M3 một fold đủ 5 classes. So full speech vs middle-third trên D13,S3,M1 (và một cấu hình D39 nếu budget). Chọn region cho grid bằng validation; mặc định full crop hợp lý cho HMM vì giữ thời gian, nhưng đề BT3 kế thừa BT2 chưa rõ phạm vi nên giữ explicit comparison, ghi cách hiểu; nếu GV yêu cầu middle, giữ mandatory grid theo middle và full là variant.
- Mandatory grid: D13/26/39 × S3/4/5 × M1/2/3, 5 folds. D0 crop/middle (hoặc region đã chốt, ghi), stable topology/regularization policy áp dụng mọi config; không đổi priors riêng cho từng lớp trừ deterministic recovery đã quy định. Pilot reusable. Lưu 27 dòng summary + per-fold counts, failures, fit durations, mean occupancy; heatmap 3 panel D (states × mixes). Đánh FAIL nếu thiếu class model; config không đủ 5 valid folds không đủ điều kiện winner. Báo toàn bộ attempts.
- P1 E1: compare reference-style GaussianHMM/ergodic M1 (adapted D and group split) vs left-right tại 1 cấu hình tương ứng, nếu đủ budget; không dùng demo accuracy làm comparator bài thi. E2: random/default init vs temporal init cùng regularization trên 1–2 stress configs (seed42; 7/2026 nếu cần stability); E3: ablate regularization (same init, safe failure handling), report success/failure + convergence; E4: D1 segmentation vs D0 fixed grid winner. Nếu đã dùng temporal + regularization để tránh collapse trong mandatory baseline, gọi chúng là stable baseline, còn unregularized là diagnostic, không bắt baseline lỗi cố chạy nhiều lần. E5 (P2): compare unordered GMM-class likelihood với HMM matched feature set và gần tương đương total components nếu có thời gian, để đo lợi ích temporal ordering; không khẳng định capacity bằng nhau chỉ vì số mixture giống.
- Chọn best valid config trên OOF, refit toàn train, log 5 convergence curves raw LL + per-frame; vẽ Viterbi alignment trên sample validation đã chọn fixed rule (1 đúng + 1 sai, hoặc khi không sai ghi rõ), không gán latent state = phoneme nếu không GT. Viterbi path giữ original time. Export model bundle, prediction/confusion theo §2.

Gate: 27 configs attempted/valid status rõ; model winner valid 5 folds; 5 models refit khi split chốt; finite predictions, save/load, convergence evidence và `PHASE_04_REPORT.md`. Nếu chưa chốt split, lưu provisional OOF, không official test.

## 7. Phase 05 — BT4 GMM-HMM 52 isolated words

### 7.1. Mandatory fixed-topology baseline

Reuse §3 MFCC39 ONLY (13+delta+delta2), §6 model contract and regularization; D0 full speech crop, preserve internal pauses, never middle-third for words. 52 independent word models, uniform priors; labels VC001..VC052 numeric code join (including VC052 two syllables), shared scaler across all classes. Validate 20 speakers, 52 labels/speaker, 1040 samples from Phase00 manifests; manual label review pending flagged, not an excuse to re-label. 5 grouped folds (each 16 train speaker/4 val speaker). Pilot S3/M1 and S7/M3, D39, one fold all 52 models. Fixed grid S=3,4,5,6,7 × M=1,2,3 =15 configs, 3900 fits across 5 folds. This is a proposed range (not prescribed exactly by GV); justified by short words and nominal support constraints. If pilot finds S7 infeasible, still record attempted config/error and limit repeated trials; no silent omission. Reuse pilot results. Freeze segmentation and HMM policy for grid; selected by same §2 rule. Log all 52 classes and convergence, confusion 52×52 (full matrix SVG/CSV/PDF, row-normalized optional and top confused pairs for report), recall per class, OOF predictions and baseline ranking. Do not claim 52-class accuracy from Phase00 single-class smoke.

### 7.2. Proposed Data-aware HMM Topology (P1)

Hypothesis: a fixed state count mismatches short vowels vs long/multi-syllable commands and may waste limited acoustic training data. Use shared topology allocation rule estimated from each fold train, **not independently tune 52 classes on val**. Use S_base and M from fixed-grid winner. For class c: let d_c be median valid speech-frame count on fold train; d_ref median of 52 d_c; `S_duration = clip(round_half_up(S_base * (d_c / d_ref)**beta), 3, 7)` where beta=0.5 or 1 (max two variants; beta=0 is fixed control). Use reliable crop, consider duration distorted by internal inactivity; if severe use count of active frames as alternative only once, declare before run. Effective support proxy `N_c = total crop frames in fold train`; set `S_support = floor(N_c / (M * q))`, q=2D (78 frames/component) proposed conservative nominal warning threshold, not statistical guarantee because frames correlated. `S_c = max(3, min(S_duration, S_support,7))`; if S_support<3, flag support warning, still try 3, don't silently reduce M; record actual occupancies, invalid model failure and fixed recovery policy. Duration-only (no support cap) vs duration+cap for beta=.5 preferred, beta=1 optional if evidence. If policy collapses to same S for all classes, report no meaningful contrast, don't force variety. Compare fixed best vs variable-state models same D/M, folds, normalization, detector, scoring and EM budget; evaluate accuracy, failure, parameter total, per-class recall, runtime, state allocations and occupancy. Keep fixed baseline if variable not better or no robust benefit. Optional phonetic-informed analysis: annotate syllable/phoneme count by Vietnamese speaker only if reliable; do not infer phoneme counts by Unicode length, treat VC052 as known multi-syllable. No test-set-derived state allocations. If used as additional feature, restrict to training labels and document mapping. No individual per-class state tuning on validation with only 4 val utterances/class/fold.

### 7.3. Other variants and resource policy

W-E1: compare D1 full-crop/padding to D0 at fixed-grid winner (protect consonants); if D1 selected, use same detector in fixed vs data-aware contrast, not confound topology with segmentation. W-E2: data-aware policy as above. W-E3 (P2): augmentation train-only, one mild noise condition or gain perturbation; keep original and augmented same speaker group, never augment before split; no pitch shift that changes tone without justification. W-E4 (P2): tone-aware score fusion ONLY if OOF errors reveal phonetic/tone-confusable pairs and voiced pitch extraction reliable on train review. Extract F0/voicing over voiced frames, normalize log F0 per utterance median with missing-voiced mask; avoid speaker statistics from validation/test utterances as a group; short trajectories interpolate only within voiced runs, compare class contour model with common scaling, tune one global fusion weight on grouped CV (0 plus small 1–2 weights). Keep MFCC39 baseline untouched; report hybrid as optional. Do not claim tone pairs or ground truth from label spelling alone; not necessary to implement if signal weak. W-E5 (P2): confidence margin = score_top1-score_top2 on same normalized scale; report risk-coverage on OOF; no rejection in mandatory closed-set predictions; do not treat likelihood margin as calibrated probability. Do not spend time on speaker clustering/diarization, app UI, DL. If time constrained: do W-E1 and W-E2 only after grid.

### 7.4. Final model and exam-day inference

Select fixed/proposed winner before official test and refit on all 20×52 train; common scaler, frozen label_map NFC, topology per class based on full train, model version/hash, full convergence data for each 52 classes. Store 52 models plus scaler, feature config, segmentation, model metadata, env. Only deserialize trusted self-generated bundle. Verify roundtrip score/predictions before release. If baseline vs proposed both to be tested, pre-register before exam; do not switch models based on official results. Export `reports/PHASE_05_REPORT.md`, `bt4_cv.csv`, `bt4_ablation.csv`, `word_topology.csv`, model health CSV/LL histories, confusion and fixed/proposed comparison.

Build `scripts/run_exam_bt4.py` or CLI wrapper to accept user-specified test directory (recursive WAV; validate unexpected layout; map filename numeric suffix to known VC code; case/padding variations documented; TextLabels if supplied verify same label map and fail on conflict). Do not require test folder names A–T; record speaker IDs from folders when available, otherwise UNKNOWN. For unknown filename truth, still predict and mark truth unknown; report accuracy only with verified labels and label coverage; no infer truth from prediction. Fail invalid files explicitly. Outputs `predictions.csv`, `metrics.json`, `confusion_counts.csv`, `confusion.png/svg`, `summary.md`, runtime, integrity/error list; if truth incomplete, label known-subset metrics as such. No train/tune in inference; no Internet dependency. Include clear CLI `--input`, `--bundle`, `--output`, `--labels` optional; dry-run using held-out validation bundle, record performance and commands; test unknown folder path containing Unicode/spaces. Prepare exam-day quickstart with exact commands and offline env/bundle. Gate: 15 configs attempted, final winner valid 5 folds, 52 model bundle and dry-run, official test NOT_RUN until GV provides it.

## 8. Phase 06 — Cross-task robustness, ablation and explainability

**Run after mandatory grids; use frozen OOF fold models and predictions, never choose new hyperparameters on official test.** Compare BT1/2/3 on common vowel val IDs and BT4 separately. For each task compare required baseline winner and proposed winner. If no gain clean or robustness, record negative result rather than fabricate. Use no test data for diagnostic experimentation. Optional clean official comparison already frozen §2.

### 8.1. Robustness matrix (P1)

Primary conditions: clean, AWGN at SNR 20/10/0 dB (one realization per utterance/level using deterministic hash(seed,file_id,condition), same noise base across methods, generated in waveform domain before detector). Define reference signal power on common D0 active/crop or annotated region once from clean utterance (not per method; document heuristic), noise power on same region; scale noise to target `sigma = sqrt(P_signal / (P_noise*10^(SNR/10)))`; log actual injected SNR and clipping; use float arrays no quantization/clipping unless explicitly modeling it; avoid peak normalizing away gain stress. This is controlled additive noise experiment, not measured real-world acoustic SNR. Do not use original SNR proxy as exact truth. Include gain x0.5 and x2 in float (no clipping; report if would clip PCM), optional speed perturbation (0.9/1.1 via defined resample/time-stretch method, clearly report whether F0 changes; not required). No train augmentation in primary clean-trained robustness. Use same fold models, don't refit per noise. Record accuracy, macro F1, relative drop from clean in percentage points, failure/fallback count. Plot accuracy vs SNR and gain table; 0 dB challenging, no promise improvements. If repeated noise seeds affordable use 3 for uncertainty, optional not necessary; use seed42 first. P2 real recorded noise only if lawful source already available, not mandatory.

### 8.2. Ablation, errors and model diagnostics

Export consolidated table per task: baseline and changes vs clean, paired delta accuracy (pp), macro-F1, runtime and parameter count where relevant. For combined config compare remove-one component only if needed; prioritize already computed one-change contrasts, no redundant retrain. Analyze OOF correct/incorrect examples with fixed selection rule (highest confusion count, stable lexicographic file id); no cherry-pick. BT1/2 compare raw spectra and log-MFCC/centroid distances; BT3/4 plot waveform, spectrogram, Viterbi state paths, LL curves (all classes stored; representative curves in report, include nonconverged/cap cases). Confusion row/col labels clear; report per-class sample support. Formant analysis P2: LPC/cepstral envelope and F1/F2 plot on train/OOF subset, sanity check bandwidth and peaks, acknowledge no formant GT; no claim Hz accuracy; analyze overlap not causal proof of errors. Avoid asserting each HMM state is phoneme. Compare vowel BT1/2/3 using same CV protocol; no direct comparison of 52-word BT4 and 5-class vowels as equal tasks. If topologies differ, report total emission degrees parameters `sum_c S_c*(M*(2D)+(M-1))` excluding A; note actual free transition params depend topology. Runtime measured same hardware/thread settings, separate one-time features and per-utterance inference; report cold/warm if relevant.

Deliver `reports/PHASE_06_REPORT.md`, `robustness_metrics.csv`, `ablation_summary.csv`, `error_analysis.md`, publication-quality plots. Gate: at least clean and noise comparison for P1 models, no unsupported claim of scientific novelty, all plots from real run or clearly labeled illustration. If resource constrained, run clean + SNR10 then remaining levels, not extra P2.

## 9. Phase 07 — Lock, refit, official vowel test, report and presentation

### 9.1. Sign-off and final vowel evaluation

Check B01 user/GV decision; no official test until confirmed. Freeze train and test manifest hashes and configuration registry. Refit selected BT1/2/3 and all required BT1 N / BT2 K baseline configs on full train; execute single batched official evaluation (same test IDs) and save immutable run. Mark CV-selected vs descriptive test-best confusion exactly as §2; do not tune post-test. If B01 unresolved, complete provisional CV and refit artifacts explicitly provisional, leave official results `NOT_RUN`, no invented 105-file results. If new data supplied only rerun impacted phases under versioned splits. Word official test stays pending until exam. Do not use test accuracy in report before actual execution. Include prediction file per required configuration, highlight max diagonal/off-diagonal for vowel confusion; if all correct, say no off-diagonal; include ties. Correct denominator actual sample count, don't force 105.

### 9.2. Report PDF <=20 pages

Write concise step-by-step report based on actual artifacts; no generic theory chapter. Suggested page budget (including cover/references, adjust layout):

| Section | Pages |
|---|---:|
| Cover + task/data/protocol | 2 |
| Reproduction and shared preprocessing | 2 |
| BT1 baseline, improvement, results | 3 |
| BT2 baseline, improvement, results | 3 |
| BT3 grid, convergence, results | 3 |
| BT4 grid, topology, results and test readiness | 4 |
| Robustness, ablation, limitations, conclusion | 2 |
| References and reproduction links | 1 |
| Total maximum | 20 |

Every section: input/output, implementation steps, actual plots, mandatory table, error analysis + short rationale. Cite source by author/title/year/page, Phase00 reference status and patches. Slide 19 typo 0.98% recorded as source text; use 83/84=98.81% from patched run and explicitly not official. For BT4 show CV data, no test claim until exam; add test-day output separate if submission procedure permits. Distinguish proposed experimental contribution vs research novelty; no inflated claims. Keep 52×52 matrix legible as full digital artifact, in 20-page report may show compact heatmap plus top pairs and link. All LL per-class exported, representative and summary in report with reference to full figures. Report actual split mismatch and resolution. Data source/privacy not expose personal paths. Vietnamese prose natural, concise.

### 9.3. Slides PDF — 20-minute talk

Target 14–18 content slides (not mandatory count), suggested timing: overview+reproduction+DSP 3 min, BT1 3 min, BT2 4 min, BT3 4 min, BT4 5 min, conclusion/limitations 1 min. Focus on procedure, plots, before/after results; no long theory. Use actual generated plots; avoid screenshots of dense code; show 1–2 representative algorithm pseudocode where helpful. Word test still unknown, include a concise test command slide or appendix. Prepare speaker notes separately, rehearse time.

Deliver PDF report, PDF slides, editable sources if useful, evidence index. Verify report page count <=20, render/view figures, units, filenames, consistency metrics and legends. Follow existing course template if available; confirm Teams rules and repo access with user before public push.

## 10. Phase 08 — Final release and exam readiness

One clean environment run, exact command reproducibility (not repeat whole grids), verify model/checksum, scripts, manifest paths, Unicode, disk, dependency imports and report artifacts. `run_exam_bt4.py` dry-run held-out validation test with correct labels, one unknown-label input, malformed input handling; ensure no call to train, model file not overwritten. One optional mic/demo is not required, no time spent unless GV requests. Check Github meaningful commits, no secrets/private raw audio/upstream license issues; provide clean repo instructions and commit hash, user controls push. Submission checklist: report PDF <=20, slide PDF, GitHub link, form ready before 20:00 11/12, close 20:05; test-day model bundle offline. Do not claim submission completed without actual user/authorized action. `reports/FINAL_COMPLETION_REPORT.md` contains requirement checklist with links to artifacts, results, known failures, official test statuses, commands and limitations.

## 11. Execution sequence, time budget and gates

Dates below are target windows (not guarantees; runtime measured after pilot). Complete core before optional enhancements. No need to request approval for every trivial phase; report meaningful milestones and continue independent work. Stop at hard gates only (official test, dataset split decision, publish actions). Codex should run real experiments and produce evidence, not only write scripts. If asked to run one phase at a time, respect scope.

| Phase | Target dates | Critical output | Gate |
|---|---|---|---|
| 00 | done 01/12 | Audit, port, patched HMM demo | PASS with limitations |
| 01 | 01–02/12 | shared DSP, segmentation, conventions, review | deterministic, full train coverage |
| 02 | 02–03/12 | BT1 3 N, ablation | grouped CV, templates |
| 03 | 03–04/12 | BT2 K1–5, ablation | grouped CV, centers |
| 04 | 04–06/12 | BT3 27 configs, stable GMM-HMM | valid winner, 5 models |
| 05 | 06–08/12 | BT4 15 configs, adaptive topology | valid winner, 52 models and CLI |
| 06 | 08–09/12 | robustness & diagnostics | paired comparisons, actual plots |
| 07 | 09–10/12 | freeze, official vowel test if signed off, PDF/slides | audit report <=20p |
| 08 | 10–11/12 | offline rehearsal, release checklist | ready before deadline |

Parallelize only independent tasks (BT4 parser and HMM pilot after DSP contract, report sections after results); do not wait for vowel split to do BT4. Pilot high priority early after Phase01; if CPU cost high, start mandatory HMM grids early and run BT1/2 while checkpoints advance. Prioritize P0 all tasks, then P1. Optional P2 cut order: tone fusion, augmentation, confidence, formants, alternate GMM, extra seeds. If there is no robust validation improvement, deliver valid baseline plus negative ablation; no fake "proposed winner". If mandatory configs fail, status and reasons must be visible, not hidden.

## 12. Codex phase report template (write after each phase)

`reports/PHASE_XX_REPORT.md` + `phaseXX_status.json`:
- Scope completed, current commit/config/data hashes and exact commands.
- Actual data/feature counts, split IDs, experiments run and statuses (PASS/FAIL/BLOCKED/NOT_RUN), actual results tables, plots relative paths.
- Changes to algorithms and files, rationale, source mapping; no invented results.
- Selected config and decision rule; all failed cases/retries; limitations and blockers.
- Checklist required artifacts + existence verification; next phase actions; human decisions pending; official test untouched/executed with reason.

Minimum JSON keys: `phase`, `status`, `dataset_version`, `split_status`, `official_test_status`, `completed`, `failed`, `blocked`, `selected_configs`, `artifacts`, `next_actions`. Update status truthfully. On issue, diagnose once, targeted patch, continue independent work. Avoid repetitive testing and redundant downloads.

## 13. Primary source mapping for final report

- Updated exam DOCX pp1–7: binding requirements (current version includes BT4 Drive link and training-only tuning).
- Chapter6 Speech Signal Processing, time-domain lab: short-time measures and speech/silence; reference VUS port R1 (not original MATLAB run).
- Frequency-domain lab and IIT Guwahati Virtual Lab: FFT/STFT, window/shift conventions and spectral plots; R2 ports and limitations.
- CMU Spectrogram, Cepstrum and Mel-Frequency Analysis slides16–49; Rabiner & Schafer ch5 mel-cepstrum: MFCC representation; R3 exact shared-spectrum parity, not library-default equivalence.
- CITA 2021, sections2/3.1: feature matching, K-means; do not claim music retrieval accuracy is vowel accuracy.
- Mathematics for Machine Learning ch11: Gaussian mixture, EM; R4 synthetic and numerical book example.
- Rabiner 1989: HMM evaluation/decoding/training, continuous emissions/topology; slide HMM pages8, 11–18 and patched repo; Lê Ngọc Huy 2018 HTK pipeline; CITA 2017 tuning nStates/nMixes, limited data.
- Phạm Đức Thiện 2021: optional formant explanation; no GT, no formant accuracy claim.
- Ajmera & Wooters 2003: related speaker clustering/diarization, not a mandatory task; do not implement it instead of speech recognition.

## 14. First execution instruction

Start Phase 01 immediately (and pilot HMM once feature contract stable). Use provisional 140 train vowels only; official test sealed until B01 confirmed. Do not wait for BT4 test. User handles confirmation with GV, manual audio review if possible, and Teams/GitHub permission. Codex prepares review package and continues independent tasks. Implement real baseline and comparisons following this plan, report each phase, avoid redundant runs, keep scope of improvements conditional on OOF evidence.

## 15. Yêu cầu xuyên suốt bổ sung — Thực nghiệm và trình bày theo cải tiến

**Bổ sung theo yêu cầu người dùng trong Phase 01, ngày 01/12/2026.** Mục này bổ sung cho các yêu cầu bắt buộc và protocol ở §0–14; không thay baseline, không giảm ma trận bắt buộc, không mở quyền dùng official test hoặc push GitHub.

Mục tiêu không chỉ là cài đủ thuật toán mà còn làm rõ vấn đề thực tế, nguyên nhân, giải pháp nhóm thực hiện và hiệu quả có bằng chứng. Không gọi thao tác lập trình thông thường là đóng góp thực nghiệm. Mỗi cải tiến có ID ổn định và hồ sơ gồm:

1. **Problem:** hạn chế baseline với số liệu, ví dụ hoặc lỗi thực tế; tách bằng chứng dữ liệu thật khỏi kiểm thử tổng hợp.
2. **Root cause:** phân tích cơ chế; đánh dấu giả thuyết chưa kiểm chứng, không suy quan hệ nhân quả chỉ từ correlation.
3. **Proposed solution:** thay đổi cụ thể so với baseline và các thành phần giữ cố định.
4. **Before–After:** kết quả trước/sau trên cùng tập validation, cùng folds, cùng IDs, cùng seed/corruption; ghi denominator, failures và metric. Chỉ số train/proxy phải mang đúng nhãn, không thay cho accuracy nhận dạng.
5. **Ablation:** đóng góp riêng từng thành phần khi khả thi; ưu tiên một thay đổi mỗi contrast. Nếu chưa tách được, ghi `NOT_RUN` hoặc confounded, không gán toàn bộ gain cho một thành phần.
6. **Trade-off:** accuracy/macro-F1/failure, độ phức tạp/parameter count, runtime tách feature/train/inference, memory và hạn chế phù hợp.
7. **Conclusion:** giữ, loại, hoặc chờ bằng chứng. Lưu cả kết quả tích cực và tiêu cực; không cherry-pick, không hứa gain trước khi chạy.

### 15.1. Contribution tracker và contract artifact

Tạo và duy trì `reports/CONTRIBUTION_TRACKER.md` ngay trong từng phase. Mỗi ID có vấn đề, giải pháp, baseline, cấu hình, kết quả định lượng, đường dẫn figure/raw artifact, trạng thái ablation, trade-off và kết luận. Các quyết định cũ giữ lịch sử khi cập nhật bằng chứng; không xóa kết quả bất lợi.

Mỗi phase cập nhật tracker cùng `PHASE_XX_REPORT.md`/status. Run artifacts lưu paired sample table, resolved config, dataset/fold/code hashes và failures. Chuẩn bị CSV/JSON và PNG/SVG để tái dùng trong báo cáo/slide; không rerun model chỉ để đổi layout. Khi không có annotation thật, không tính boundary MAE/IoU từ heuristic; ghi `manual_review_pending` và tiếp tục công việc độc lập.

### 15.2. Hình đối chứng và cách diễn giải

Tạo Before–After plots, waveform/spectrogram/boundaries, confusion, convergence và bảng phù hợp vấn đề. So sánh trực tiếp phải chung axes/units, color limits/reference dB và điều kiện hiển thị; đối chiếu model khác dimension thì dùng LL/frame cùng định nghĩa, không lấy chênh LL giữa không gian đặc trưng khác nhau làm gain recognition. Chọn ví dụ bằng quy tắc định trước (hard-list Phase00, seed cố định, hoặc toàn bộ paired rows); nêu rõ khi chỉ minh họa.

Giữ baseline bắt buộc đúng đề trong mọi phase. Ưu tiên paired validation comparisons; train-only proxy và synthetic chỉ giúp chẩn đoán, không chứng minh tổng quát hóa. Model/config được chọn từ CV không có independent unbiased estimate chỉ vì có Before–After chart. Kết quả không cải thiện hoặc thất bại vẫn được đưa vào tracker và báo cáo.

### 15.3. Báo cáo và slide

Ưu tiên mạch **Problem → Solution → Before/After → Discussion**, gồm nguyên nhân, ablation, trade-off và quyết định. Dùng hình/số liệu tạo ngay trong phase, hạn chế lý thuyết và liệt kê công việc code. Giữ nguyên giới hạn báo cáo PDF ≤20 trang, timing 20 phút cho 4 BT, outputs/checklist đề, bản trình bày chỉnh sửa được nếu được yêu cầu và mọi gate official test trước đó.
