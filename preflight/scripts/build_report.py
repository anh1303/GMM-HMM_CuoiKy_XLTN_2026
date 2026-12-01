"""Build self-contained reports directly from executed JSON/CSV evidence."""
from pathlib import Path
import json,csv,collections,datetime
P=Path('preflight')
def load(n):return json.loads((P/n).read_text())
def table(headers,rows):return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(str(v) for v in row)+' |\n' for row in rows)
def quant(q):return table(['Đại lượng','min','p05','median','p95','max'],[[k]+[f'{v[x]:.5g}' for x in ['min','p05','median','p95','max']] for k,v in q.items()])
def main():
 a=load('logs/audit_results.json');w=load('logs/word_audit_results.json');r=load('logs/reference_results.json');h=load('logs/hmm_patched_results.json');t=load('test_integrity.json');s=load('logs/supplement_results.json');e=load('logs/environment.json');ws=load('logs/word_smoke_results.json');target=load('logs/targeted_results.json');down=load('logs/word_download_results.json')
 vr=r['R5_gmmhmm_smoke']; mf=r['R3'];toy=r['toy_hmm'];g=r['R4']
 bench=table(['Input / một lớp','D','states','mix','utterances','frames','vòng','fit s','đạt ΔLL<.01'],[[name,z['features'],z['states'],z['mixtures'],z['utterances'],z['n_frames'],z['iterations'],f"{z['fit_seconds']:.6f}",z['actual_delta_converged']] for name,ls in [('vowel /a/',vr),('word VC001',ws)] for z in ls])
 blockers=[dict(id='B01',status='BLOCKED',scope='Khóa protocol BT1–3',reason='Đề ghi train/test 105/105, dữ liệu thực 140/70; chưa có xác nhận phiên bản hoặc split được giảng viên duyệt.',required_action='Xác nhận dùng nguyên split hiện có hay cung cấp bản đúng đề; không tự chuyển file.'),dict(id='B02',status='BLOCKED',scope='Tái lập lab với đúng input tác giả',reason='Không có H.22.16k.wav, sample.wav, SA2.wav, các frame/lombard/pout mẫu; MATLAB/Octave/Scilab không có trong PATH.',required_action='Cung cấp input lab nếu cần tái lập nguyên bản; port đã chạy trên train và synthetic được bàn giao.'),dict(id='B03',status='NOT_RUN',scope='Biên chuẩn và xác thực nội dung nhãn',reason='Chưa có nhãn biên speech/voicing hoặc GT formant; numeric suffix -> VC code đã join cấu trúc, chưa nghe xác minh từng từ.',required_action='Nghe/đánh dấu danh sách khó, kiểm tra vài cặp file–TextLabels trước Phase01.'),dict(id='B04',status='NOT_RUN',scope='Thông tin Teams',reason='Workspace không có yêu cầu Teams về quyền GitHub, quy ước nộp, format test mới.',required_action='Xác nhận các yêu cầu Teams; không push ở Phase00.')]
 actions=['Xác nhận dataset nguyên âm 140/70 khác đề 105/105 trước khi khóa fold/test protocol.','Rà soát biên heuristic trên 15 nguyên âm và 15 từ khó; giữ nguyên file clipping, gắn cờ trong mọi đánh giá.','Xác minh numeric suffix -> VC001..VC052 trên vài audio đã chọn và chốt parser BT4 theo code, không theo vị trí hàng TextLabels.','Dùng grouped speaker CV 5 folds; fit scaler, thresholds, K-means và HMM chỉ trên fold train.','Dùng GaussianHMM upstream làm nguồn tham khảo, triển khai GMMHMM riêng cho đề; khởi tạo start/trans trực tiếp, kiểm tra occupancy và priors.','Sau khi người dùng đọc báo cáo Phase00, mới lập MASTER_EXPERIMENT_PLAN.md; không đợi test BT4 mới train.']
 status=dict(phase='00',phase_status='PASS',completion_scope='audit and feasible reproductions completed; PASS does not mean all original labs reproduced or Phase01 gates cleared',generated_local='2026-12-01 Asia/Ho_Chi_Minh',dataset_status={'vowels_train':{'status':'PASS','files':a['n_files'],'speakers':a['n_speakers'],'labels':5,'specification_mismatch':True},'vowels_test_integrity':{'status':t['status'],'files':t['n_files'],'speakers':t['n_speaker_directories'],'model_selection_used':False},'words_train':{'status':'PASS','files':w['n_files'],'speakers':w['n_speakers'],'labels':w['n_labels'],'source':'official exam Drive','textlabels':'PASS structural numeric-code join; human content verification NOT_RUN'},'words_test':{'status':'NOT_RUN','reason':'provided on exam day; not searched/downloaded'}},reference_run_status={'R1':{'status':'PASS','scope':'Python port + train substitute','original_status':'BLOCKED','synthetic_status':'SYNTHETIC_ONLY','matlab_status':'NOT_RUN'},'R2':{'status':'PASS','scope':'frequency lab/IIT ports; train substitute and known sine','original_status':'BLOCKED'},'R3':{'status':'PASS','scope':'NumPy/SciPy MFCC vs librosa mel/DCT shared spectrum'},'R4':{'status':'SYNTHETIC_ONLY','scope':'independent 2D EM sanity','exact_book_1d_numeric_check':'PASS'},'R5':{'original_status':'FAIL','api_only_patch_status':'FAIL','patched_upstream_data_status':'PASS','scope':'2 explicit patches; same slide18 confusion, not untouched original','train_substitute_gmmhmm_status':'PASS','upstream_commit':'fa1eee5b41eca1f9bf07f5f6b2c42e3edf99875f','word_initial_mix2_status':'FAIL','word_recovery_status':'PASS'}},blockers=blockers,recommended_next_actions=actions,phase01_ready=False,official_accuracy_bt1_4='NOT_RUN',artifact_verification='logs/artifact_verification.json')
 (P/'phase00_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2))
 report=f'''# PHASE 00 — Data audit và reference reproduction

Ngày khảo sát: 01/12/2026, giờ Việt Nam. Workspace: `XLTN/CuoiKy`, commit workspace khi khảo sát `4d0a462b47a9d2535ea287cb86b563fc799a967b`. Đây là báo cáo tiền triển khai; chưa huấn luyện hệ nhận dạng đầy đủ BT1–BT4, chưa chạy official-test accuracy, chưa khóa kế hoạch thực nghiệm chính.

## 1. Kết luận và cổng quyết định

Đã chạy audit trên **140 WAV train nguyên âm / 28 mã thư mục người nói**, **70 WAV test nguyên âm / 14 mã thư mục người nói** (chỉ integrity), và **1.040 WAV train từ / 20 speaker A–T / 52 nhãn**. Toàn bộ audio giải mã được, mono 16 kHz PCM16. Split nguyên âm thực tế khác đề 105/105: phải xác nhận nguồn/split trước khi khóa Phase01. Không tự chuyển mẫu giữa hai tập.

Đề DOCX **hiện tại có link Drive BT4 và phần yêu cầu BT4 đã ghi sử dụng train của bài**, vì vậy ghi chú “link trống / nhắc lại nguyên âm” trong plan không còn phản ánh bản hiện tại. Đã truy cập nguồn chính thức, tải đủ train và TextLabels vào bản sao riêng `downloads/words/`; không tìm hay tải test BT4. Việc audit BT4 không còn bị chặn do thiếu dữ liệu.

Demo HMM upstream có đủ 251 WAV. Bản gốc không chạy được với librosa mới; bản chỉ vá API vẫn lỗi xác suất transition. Sau hai patch tách riêng, chạy train167/test84 trên dữ liệu repo cho **{sum(h['confusion_matrix'][i][i] for i in range(3))}/84 = {100*h['accuracy']:.4f}%**, confusion trùng hình slide18. Đây là kết quả **bản đã vá**, không phải nguyên trạng upstream, không phải kết quả BT3/BT4. Có GMM-HMM smoke riêng trên một lớp train nguyên âm và một lớp train từ; mọi sequence đều có `lengths`.

{table(['Hạng mục','Trạng thái','Giới hạn'],[['Data audit train nguyên âm/từ','PASS','Nhãn biên heuristic, chưa có GT'],['Official vowel test','PASS integrity','Không đặc trưng phân bố, không tuning/accuracy'],['R1/R2 lab port','PASS','Original input BLOCKED; MATLAB/Scilab NOT_RUN'],['R3 MFCC','PASS','So mel/DCT trên cùng power spectrum'],['R4 2D EM','SYNTHETIC_ONLY','Có thêm kiểm chứng số ví dụ 1D sách'],['R5 upstream gốc','FAIL','Giữ traceback; snapshot sạch'],['R5 bản đã vá / GMMHMM substitute','PASS','Không gộp với untouched reproduction'],['BT4 test','NOT_RUN','Đúng dự kiến đề: cung cấp đầu buổi thi']])}

Các quyết định còn mở: xác nhận split vowel, duyệt biên train, xác minh vài cặp nhãn BT4 bằng nghe, quy ước FFT/MFCC chính thức và thông tin Teams. Dừng Phase00 tại báo cáo này; chưa tạo MASTER_EXPERIMENT_PLAN.

## 2. Checklist đề thi và các điểm cần chốt

Đã đọc body và bảng trong DOCX, gồm cả hyperlink OOXML. Bản trích current ở `source_extracts/exam_current.txt` là nguồn tham chiếu nội dung mới nhất trong bàn giao; bản `exam.txt` là trích ở lần đọc đầu, không dùng để kết luận link thiếu. Phạm vi từng tài liệu trong `source_inventory.md`, không tuyên bố đọc hết sách dài.

- **BT1 (20%)**: phân speech/silence; lấy 1/3 giữa vùng nguyên âm; FFT từng frame rồi trung bình frame và trung bình người nói thành 5 template; Euclidean; bảng N_FFT512/1024/2048, 5 vector cùng plot, dự đoán/đúng-sai và confusion của test tốt nhất theo đề. Cố định frame length khi so FFT. Full FFT magnitude có N chiều; rFFT có N/2+1, không gọi là N chiều. Đề chưa chốt magnitude/power/full/one-sided; đề xuất baseline full magnitude, giữ nhánh log/L2 trên validation.
- **BT2 (30%)**: MFCC13, mean-template K1 để đối chiếu; K-means riêng từng nguyên âm trên mọi frame phần ổn định của fold train; K2/3/4/5, query utterance mean so 5K centroid và lấy khoảng cách nhỏ nhất. Phần K-means gọi là nâng cao nhưng bảng K2–5 là đầu ra cần làm để nhắm đủ điểm. Không CMVN từng utterance rồi lấy trung bình MFCC tĩnh vì trung bình bị triệt tiêu.
- **BT3 (20%)**: một GMM-HMM/lớp, D13/26/39 × states3/4/5 × mixtures1/2/3 =27 cấu hình trên validation/CV; log-likelihood theo vòng/lớp, chọn cấu hình rồi refit toàn train và test một lần. Phạm vi full vowel hay middle-third chưa rõ: giữ ứng viên so bằng validation, chưa chốt theo test.
- **BT4 (30%)**: một model cho mỗi trong52 từ, D39, states theo dải có căn cứ độ dài/âm vị, mixtures1–3; grouped CV rồi refit. Input train20 speakers A–T×52, TextLabels; test cùng cấu trúc do GV cung cấp đầu buổi thi. Không dùng 1/3 giữa để cắt từ, vì mất phụ âm/chuỗi âm tiết. Current DOCX chỉ yêu cầu dùng train hiệu chỉnh và “tương tự BT3”; thông tin cũ trong plan về BT4 copy-paste phải được xem là ghi chú lịch sử.

Bài nộp: báo cáo PDF **không quá20 trang**, code GitHub theo Teams, slide PDF, trình bày step-by-step và số liệu/ảnh thay vì lý thuyết. Link mở20:00 ngày11/12/2026, đóng sau5 phút. Làm đủ4 BT:20 phút trình bày. Đề cho biết có thể yêu cầu demo tại chỗ dù mặc định không demo. Phase00 không commit/push.

BT1/2 vẫn cần bảng test từng N/K và confusion “test tốt nhất” để bám đề, nhưng cấu hình được chọn bằng validation phải báo riêng. Khóa mọi variant trước official test; không xem bảng test rồi quay lại tune. Accuracy chính=count đúng/count mẫu, kèm macro-F1/recall/runtime/failure khi Phase01 triển khai.

## 3. Workspace, môi trường và tính tái lập

Ban đầu:210 WAV,17 PDF,2 DOCX,1 plan Markdown; không tìm thấy source .m/.sce/.py/.ipynb, archive hay model của bài trong workspace trước khi tạo preflight. `.git` có sẵn, nhiều Data/docs/plan/reference PDF chưa tracked; giữ nguyên toàn bộ. Không có AGENTS.md được phát hiện dưới workspace/parent đã khảo sát.

```text
Data/Dataset_vowels/NguyenAmHuanLuyen-16k/<speaker>/<a|e|i|o|u>.wav
Data/Dataset_vowels/NguyenAmKiemThu-16k/<speaker>/<a|e|i|o|u>.wav
Data/Dataset_NhanDangTuRoiRac/          # ban đầu chỉ PDF bài báo
reference_docs/                       # 14 PDF nguồn S01–S14
learning_materials/                   # giáo trình ôn tập
plan/                                 # plan Phase00 gốc
preflight/downloads/words/train/<A..T>/<speaker><index>.wav
preflight/downloads/words/TextLabels.docx
preflight/reference_code/upstream_hmm/ # clone gốc, không sửa
preflight/reference_code/hmm_work/     # bản chạy và model tự fit
```

OS `{e['os']}`, CPU architecture `{e['machine']}` / `{e['cpu']}`, Python{e['python']}. Tên chip/core/RAM chính xác chưa đo được vì sysctl bị sandbox chặn; không suy đoán model máy. Benchmark CPU, một thread BLAS (`OPENBLAS_NUM_THREADS=1`), seed42, không CUDA/GPU. Thư viện:

{table(['Package','Version'],e['versions'].items())}

Môi trường `preflight/.venv` dùng `--system-site-packages`, tái dùng numeric packages sẵn có và chỉ cài bổ sung librosa/hmmlearn cùng phụ thuộc vào venv. Không thay package toàn hệ thống. `environment_freeze.txt` ghi snapshot pip freeze, `logs/environment.json` ghi runtime. DNS/network trong sandbox ban đầu thất bại; git clone và pip install được chạy lại qua network permission, không kết luận repo bị xóa. Các warning loky về physical core do sysctl không đọc được không phải lỗi thuật toán. `NUMBA_CACHE_DIR=/private/tmp/xltn_numba` tránh cache ghi vào source/package.

Nguồn upstream [101_HMMSpeechRecognition](https://github.com/tunghia1890/101_HMMSpeechRecognition), commit `fa1eee5b41eca1f9bf07f5f6b2c42e3edf99875f`. Không thấy LICENSE: giữ bản sao cục bộ, không khẳng định được phép public code/audio của nguồn. Không chạy microphone/network code trong demo, không deserialize model upstream; chỉ save/load pickle tự fit. Download word train có listing1040 file, tất cả khớp size và RIFF, tổng thời gian tải **{down['total_seconds']:.2f}s** (không phải runtime thuật toán).

## 4. Dữ liệu, nhãn và integrity

{table(['Tập','WAV','Mã speaker','Lớp','Định dạng','Vai trò'],[['Vowel train',140,28,5,'mono16k PCM16','audit/ports/smoke'],['Vowel test',70,14,'không thống kê theo lớp','mono16k PCM16','chỉ integrity'],['Word train',1040,20,52,'mono16k PCM16','audit/one-class smoke'],['Word test','chưa có','chưa có',52,'chưa xác thực','NOT_RUN theo đề'],['Upstream demo',251,'UNKNOWN',3,'xem reference_audio.csv','167/84 riêng demo']])}

### 4.1 Nguyên âm

Nhãn basename thuộc đúng `a,e,i,o,u`. Mỗi speaker train có đúng5 nhãn, mỗi nhãn28 mẫu; không thiếu/lặp cặp speaker–label. Mã thư mục có dạng số+ký tự, chỉ dùng như ID nhóm; không suy tên người/gender/vùng miền từ mã. Trong báo cáo dùng alias `TRAIN_Sxx`; manifest giữ `relative_path` thật để chạy lại, không phát hành manifest công khai nếu chưa rà riêng tư. Ví dụ đường dẫn đã ẩn danh:

```text
NguyenAmHuanLuyen-16k/<TRAIN_S02>/a.wav -> /a/
NguyenAmHuanLuyen-16k/<TRAIN_S02>/e.wav -> /e/
NguyenAmHuanLuyen-16k/<TRAIN_S02>/i.wav -> /i/
NguyenAmHuanLuyen-16k/<TRAIN_S02>/o.wav -> /o/
NguyenAmHuanLuyen-16k/<TRAIN_S02>/u.wav -> /u/
```

{quant(a['quantiles'])}

Không file decode lỗi/all-zero/clipping, không duplicate byte hoặc PCM trong train. Raw có19.886 frame hoàn chỉnh; sau crop span heuristic15.218; 1/3 giữa4.836. Middle count min9, median33, max99; 0/140 dưới9 frame. Đây là **số frame hình học của crop**, không phải số frame voiced chuẩn. Có16/140 file mà dưới50% frame ở1/3 giữa vượt ngưỡng hoạt động heuristic; median active fraction{100*s['middle_active_fraction']['median']:.1f}%, min{100*s['middle_active_fraction']['min']:.2f}%. Vì vậy chưa được coi middle-third hiện tại là vùng ổn định đáng tin.

Các duration outlier theo1.5IQR: {', '.join(s['duration_outliers_iqr'])}; chưa loại mẫu nào. Kiểm tra gần trùng train-only:1.002 cặp có chênh duration≤5%, max absolute cross-correlation toàn waveform chuẩn hóa={s['train_near_duplicate_check']['max_observed']:.5f}, không cặp vượt0.98. Đây không phải kiểm tra mọi bản cắt/time-stretch; near-duplicate cross official-test chưa chạy. Không có cơ sở tuyên bố không tồn tại mọi dạng leakage.

### 4.2 Từ rời rạc và TextLabels

Nguồn đúng từ hyperlink đề: [Dataset_NhanDangTuRoiRac](https://drive.google.com/drive/folders/1cI1Osib9oFyVJT878WEDKrw-AWsg-YIc). Ban đầu local chỉ có PDF; Phase00 tải bản sao train chính thức vào preflight, không đổi Data. Speaker A–T đủ20, mỗi speaker52 file; mỗi lớp20 mẫu, không thiếu/lặp speaker–label. Không file decode lỗi/all-zero/nhỏ hơn100ms, không duplicate byte/PCM, không collision byte với vowel train hoặc official vowel test metadata đã hash.

TextLabels thực tế là **DOCX**, ZIP chứa XML UTF-8 không BOM; bảng gồm4 cặp `(VCxxx, từ)` mỗi hàng. Đọc row-major sẽ ra001,014,027,040,002,015…: **không gán class theo thứ tự xuất hiện**. Join suffix số trong `A01.wav`/`A1.wav` (parser cho cả hai) đến `VC001`; kiểm tra prefix trùng thư mục, index1..52, full coverage, không code/raw-label collision; output NFC. Đây là join cấu trúc được kiểm tra toàn bộ filename; chưa nghe xác thực từng audio phát âm đúng nhãn.

Ví dụ `A01.wav -> VC001 -> Chủ`, `B08.wav -> VC008 -> Trước`, `C35.wav -> VC035 -> Không`, `D38.wav -> VC038 -> Một`, `T52.wav -> VC052 -> Thổ địa` là minh họa quy tắc; filename thực dùng tra manifest vì padding có thể khác. Danh sách52 nhãn chính xác trong `manifests/word_labels.csv`, không cần đoán transcript từ basename. Từ cuối chứa2 âm tiết, không mặc định tất cả “từ rời rạc” đều một âm tiết.

{quant(w['quantiles'])}

Có **1 file clipping**, `train_word_0691`, speaker N, VC015 “Tăng”: peak1.0, clipping ratio0.00021708 (0.021708% số mẫu), chưa loại/sửa. Toàn train170.617 raw frame và90.290 frame crop. Internal inactive frame median7, p95122, max210 phản ánh cả pause/nhiễu/rìa trong span; không tự nhận tất cả là khoảng lặng thật hoặc bỏ phụ âm yếu. Từ không được cắt middle-third. Chọn minh họa cố định speakerA và index1/8/9/20/34/35/38/52, không chọn theo kết quả nhận dạng; có8 figure waveform/STE/MA/ZCR/spectrogram. 15 file khó riêng trong `manual_review_words.csv` để người dùng nghe/đánh dấu biên; vowel cũng có15 file riêng.

### 4.3 Cách đo và giới hạn chất lượng tín hiệu

Decode float64 [-1,1], RMS/peak/DC trên tín hiệu chưa DC remove; clipping là tỷ lệ abs(x)≥1−1/32768. Framing30ms=480 samples, hop10ms=160, chỉ complete frames `1+floor((D−L)/U)`, thời điểm `start+L/2` theo convention lab. DC removal toàn utterance rồi Hamming đối xứng. STE=mean(windowed²), MA=mean(abs(windowed)); nguồn Chapter6 có cách ghi sum nên kết quả khác hệ số L, không trộn thang ngưỡng.

Preliminary activity threshold dB=max(p10(STE_dB)+6, peak(STE_dB)−35), floor STE1e−12; active nếu lớn hơn ngưỡng. Crop từ đầu frame active đầu đến cuối frame active cuối, **không xóa khoảng lặng ở giữa**. Dùng chung heuristic khảo sát, chưa được chọn bằng accuracy hay nhãn test. Silence ratio là tỷ lệ frame không active; SNR proxy=10log10(median active STE / median inactive STE), bị selection bias bởi chính energy mask, không phải SNR đo với noise ground truth. Tiếng quạt/breath/room noise không được phân loại bằng nghe trong Phase00. Khoảng lặng dài trong crop hoặc16 middle bị nhiễm là bằng chứng cần rà biên, không có chứng cứ để chốt detector tối ưu.

### 4.4 Official test và leakage

70 test WAV giải mã/hash được,14 mã thư mục, sample rate16k. Không byte/PCM trùng train, không byte duplicate nội bộ test, không mã thư mục gốc giao train/test. Hash PCM chuẩn hóa cách decode: float64 little-endian, kèm sr và shape; không resample/normalize gain nên không bắt mọi bản gần giống. ID thư mục không trùng **chưa chứng minh** người nói thật độc lập, vì chưa có roster xác thực; không suy hai người là một từ ID.

Test không đi vào scaler/K-means/HMM, plots signal, thống kê distribution theo lớp, nghe mẫu hay accuracy. `test_integrity.json` tách riêng. BT4 chưa có test là đúng thiết kế đề; không cần chờ test để bắt đầu train. Dự kiến khóa cấu hình trên train-group-CV rồi mới chạy official test theo đề.

## 5. Chạy tham chiếu R1–R5

Lệnh chính, lỗi và patch trong `reference_runs.md`; số liệu máy đọc ở `logs/reference_results.json`, `logs/hmm_patched_results.json`, `logs/word_smoke_results.json`, `logs/targeted_results.json`.

### R1 STE MA ZCR VUS

Python port từ lab pp8–9, không có MATLAB/Octave và mẫu lab nên **original BLOCKED**. `reference_code/vus_completed.m` là completion tách riêng, **NOT_RUN**, đổi wavread→audioread và sửa index cuối; Python port thực sự chạy trên train_0001 và silence/sine1000Hz/noise seed42 (mỗi1s,98 frame). E threshold mean/2; Z threshold1.5mean−0.3sampleSD; bổ sung điều kiện còn trống: E>threshold→voiced1, else Z>threshold→unvoiced0.5, else silence0. Không khẳng định rule bổ sung là đáp án duy nhất. Source dùng zero-crossing **count**, sign(0)=0 theo MATLAB code, không gọi count là normalized rate. R1 silence E=0/Z=0; mọi output hữu hạn. VUS samplewise nearest đã chạy, chỉ có0/.5/1, extrapolate edge giữ nhãn; linear/cubic không dùng cho nhãn categorical. Figure train có cả đường MA bổ sung. Không có voiced/unvoiced GT để đo accuracy VUS.

### R2 FFT STFT spectrogram và IIT

Port train substitute: narrow30ms/hop10ms, wide5ms/hop3ms, FFT1024 theo code lab (MATLAB đối số thứ3 là overlap20ms/2ms). Cùng ref1 và thang dB80 chung, power10log10 tương đương magnitude20log10 khi floor tương ứng, không gọi là PSD chuẩn density nếu chưa normalize window/fs. FFT toàn signal và frame arrays lưu NPZ. Sine1000Hz peak đúng{r['R2']['sine_peak_hz']:.0f}Hz, Nyquist{r['R2']['nyquist_hz']:.0f}Hz, silence hữu hạn, frame count kiểm tra. Trục rfftfreq bao gồm Nyquist; source cũ loại Nyquist/linspace không nhất quán được ghi rõ ở port.

IIT single-frame helper chạy rectangular/Hamming/Hann,240 sample và zero pad10.000 mỗi đầu theo đoạn code, với train substitute16k nên240 mẫu=15ms (input gốc có thể8k), không gọi là30ms tương đương vật lý. Lưu cả giá trị `10*ln(abs FFT)` theo nguồn và plot20log10 magnitude, không gán natural log là dB. `yy` chưa định nghĩa ở nhánh so3/30/300ms là lỗi nguồn đã ghi nhận, chưa tái lập cả nhánh đó. Zero padding chỉ tăng mật độ bin, không tăng độ phân giải vật lý. Pitch lab trên pout/H.22 không chạy vì thiếu input; không cần suy gender/age từ train.

### R3 MFCC và delta

Config thực chạy: sr16000; DC remove, pre-emphasis0.97 liên tục trước framing; frame480/hop160; Hamming đối xứng; FFT512 power không chia N;26 mel HTK continuous triangles, fmin0/fmax8000, không area norm; ln floor1e−12; DCT-II ortho;13 hệ số gồm c0, không thay c0 bằng energy; center=False/padding=False. So NumPy triangles/SciPy DCT với librosa cùng **custom power spectrum**: max abs MFCC error={mf['mfcc_max_abs_error']:.3g}, mel-bank error={mf['filter_max_abs_error']:.3g}; tolerance numerical1e−10 dùng cho cùng công thức float64. Không suy mọi library frontend/mặc định tương đương.

Đã xác minh các shape(T,13)/(T,26)/(T,39), kể cả T1/2/3/5 và chuỗi train. Delta dùng Savitzky–Golay width9, order1/2, mode nearest (edge repeat; không dùng mode interp khi T<9), mọi output hữu hạn. c0/log-energy, log base, magnitude/power, Slaney/HTK và mean normalization upstream36D đều khác convention: phải khóa trước CV. Plot log-Mel/MFCC1 train và plot distribution mean/PCA train là khảo sát, không phải mô hình K-means BT2.

### R4 EM và HMM toy

2D GMM seed42 có600 điểm,2 thành phần full covariance; log-likelihood trung bình cuối{g['history_average_log_likelihood'][-1]:.8f}, total{g['total_log_likelihood']:.6f}, weights sum1, covariance min eigenvalue{g['min_cov_eigenvalue']:.6f}, history hữu hạn không giảm. **SYNTHETIC_ONLY**: không dùng data/figure2D gốc MML. warm-start1 iteration mỗi bước, trục plot là average LL, không nhầm total với sklearn lower bound của bước khác.

Bổ sung chạy đúng dữ liệu số1D MML `[-3,-2.5,-1,0,2,4,5]`, means[-4,0,8], variances[1,.2,3], weights1/3. NLL ban đầu{ -target['mml_running_example']['total_log_likelihood_history'][0]:.6f}, sau1 M-step{ -target['mml_running_example']['total_log_likelihood_history'][1]:.6f}, khớp số làm tròn28.3→14.4 trong sách. Đây là kiểm chứng ví dụ số bằng code độc lập, không chạy code tác giả.

Toy HMM2 trạng thái/3 quan sát: forward={toy['forward_probability']:.8f}, backward={toy['backward_probability']:.8f}, enumerate8 path={toy['enumeration_probability']:.8f}; Viterbi path{toy['viterbi_path']}, xác suất{toy['viterbi_probability']:.8f}. **SYNTHETIC_ONLY**, không speech result. EM GMM không đồng nhất Baum–Welch của HMM.

### R5 repo slide17 và GMM-HMM train substitute

Đã đọc source trước chạy. Backend thực: `GaussianHMM`, states9 mỗi lớp, diagonal covariance mặc định, score log likelihood, params stmc/init mc, seed42, max_iter300. MFCC upstream12 + delta + delta2=36 chiều, librosa.load mặc định resample22050Hz, frame25ms/hopfloor(22050*.01)=220, FFT1024, center default, mean subtraction per utterance. Đây không phải MFCC39 theo đề. Split train_test_split riêng mỗi class, test_size.33, random_state42, không group speaker, `os.listdir` không sort; lưu đúng split file đã dùng thay vì hứa seed đủ tái lập mọi OS. Không có metadata speaker đủ xác thực tính độc lập.

1. Chạy untouched source trong working copy: **FAIL** TypeError positional `librosa.feature.mfcc(y,sr,...)` ởlibrosa0.11.
2. Chỉ sửa `y=y,sr=sr`: chạy fit nhưng evaluation **FAIL** transmat có row sum0. Nguyên nhân source đưa vector/matrix xác suất vào `*_prior` thay vì khởi tạo `startprob_`/`transmat_`; prior có số<1 làm pseudo-count MAP không hợp lệ cho ý định khởi tạo.
3. Sửa tối thiểu thứ2: bỏ prior truyền sai, giữ neutral default1, gán startprob_/transmat_ trực tiếp trước fit; init mc như nguồn, không đổi states/features/split. Bản đã vá **PASS**, train167/test84,3 lớp `[cothe,khong,nhung]`, fit tổng{h['fit_all_classes_seconds']:.6f}s. Source per-class print dùng accuracy tích lũy: JSON predictions/confusion là số chuẩn.

{table(['Nhãn thật / dự đoán','cothe','khong','nhung'],[[label]+row for label,row in zip(h['class_names'],h['confusion_matrix'])])}

Số đúng83/84,98.8095%, trùng confusion trên ảnh slide18 đã xem. Slide19 ghi0.98% vẫn ghi nguyên văn, không tự sửa slide thành98%. Bằng chứng local thuộc bản vá và split repo, không suy về52 từ hay dữ liệu bài thi. Full monitor histories, predictions và split trong JSON; models tự fit tại hmm_work/models_train. Các patch/version đều lưu; upstream git status sạch.

Smoke GMMHMM riêng, fixed self/next left-right3 states, start state0, final absorbing, diag covariance; cả2 cấu hình đều truyền lengths nên không tạo transition qua utterance. Vowel D13 trên28 chuỗi /a/, scaler fit chỉ class train. Word D39 trên20 chuỗi VC001, scaler fit chỉ class train. Không đánh giá accuracy vì chỉ fit một class.

{bench}

Vowel mix1 đạt ngưỡng ΔLL, mix2 chạm cap20 nên không được gọi đã hội tụ chỉ vì `monitor_.converged` trảTrue ởcap. Các covariance dương, probabilities chuẩn hóa, decode finite, save/load score abs error0. Word mặc định mix2 từng tạo NaN weights/covariance: giữ log `word_smoke_initial_failure.log`. Một lần recovery có mục tiêu: temporal thirds→KMeans within state khởi tạo; variance floor.001, weights_prior1.01, means_weight.001, covars_prior0, covars_weight.01. Kết quả recovery ở bảng; đây là MAP regularization, data LL có thể không đơn điệu, giữ đầy đủ history. Không dùng test chọn sửa này. Không đảm bảo min_covar constructor là variance floor sau mọi M-step.

LPC sanity độc lập trên10 train center frames: order18/preemphasis.97, lấy root positive angle,90–5000Hz/bandwidth<700 không phụ thuộc label;0/10 thiếu3 candidate. Sắp thứ tự F1<F2<F3 là kiểm tra cấu trúc, phần nào tautological do sort, không chứng minh đúng formant. Envelope và khoảng cách peak lưu, chưa có GT nên không báo sai số Hz hay dùng formant làm classifier.

## 6. Khả thi và nguy cơ overfit

BT1/2 khả thi vì mọi train16k/mono và coverage cân bằng; rủi ro lớn hiện tại là biên, gain và speaker variability. RMS vowel min0.00654/max0.11138 (tỷ lệ~17 lần); dùng Euclidean trên magnitude thô dễ chịu ảnh hưởng gain. Plot MFCC/PCA cho thấy sự chồng lấp nhiều class ở phép chiếu train; không dùng nó để dự báo accuracy. Cải thiện biên trước khi tăng phức tạp model.

GMM-HMM: chỉ28 utterances/lớp vowel và20 utterances/lớp word, dù có nhiều frame thì các frame overlap/tương quan mạnh. Ví dụ vowel/a/ có2.957 full-crop frame,938 middle frame; states5×mix3 chỉ~62.53 middle frame/state-mixture theo phân bổ đều. D39 diagonal emission parameters=states×(mix×2D+mix−1), cấu hình5×3 có1.180 tham số emission/lớp, chưa tính transition. Không thể coi62 frame correlated đủ để ước lượng78 tham số mean/variance đáng tin. Fold train còn khoảng80% utterance, dữ liệu còn ít hơn. Actual occupancy có thể lệch mạnh dù nominal đủ; đã thấy word mix2 NaN, là bằng chứng thực về nguy cơ init/collapse.

`nominal_occupancy.csv` bao phủ vowel full/middle states3–5 mixtures1–3, `word_nominal_occupancy.csv` bao phủ52 labels states3–7 mixtures1–3; chỉ đếm/ước lượng support, **không phải grid training**. Actual posterior frame mass smoke có trong JSON, không đồng nhất mixture occupancy. Trước Phase01 phải log min occupancy/component, covariance, finite score, đạt cap hay ΔLL thật cho từng model.

Ước tính thô, **không phải số đo full CV**: BT3 27cfg×5fold×5class=675fits, lấy khoảng thời gian one-class vowel đo ở bảng nhân675 chỉ là lower-order budgeting cho3states/D13, không đại diện D39/states5/mix3. Nếu BT4 chọn15cfg (states3..7×mix1..3),5fold×52class=3.900fits; nhân runtime word smoke là extrapolation sơ bộ, cộng feature extraction, initialization, validation, IO/refit và số vòng lớn hơn. Không khóa wall time từ smoke20iter. Dự kiến đặt cap50–100iter, tol có định nghĩa per-frame/total rõ ràng, dừng model khi NaN/zero occupancy, không âm thầm drop file/model. Chạy một fold pilot trước ma trận đầy đủ, dự trù ít nhất hệ số3 cho phần chưa đo; time budget cuối khóa sau pilot.

## 7. Hướng triển khai đề xuất cho Phase01

1. **BT1**: giữ baseline full N-point magnitude FFT + average frame→speaker→class + Euclidean đúng đề. Hai cải tiến ưu tiên: noise-floor/hysteresis/độ dài tối thiểu để bỏ spike ở rìa dựa trên train boundary audit; L2-normalization hoặc log magnitude được so bằng validation vì gain biến thiên lớn. Giữ frame30ms cố định khi đổi NFFT; zero padding không thay resolution vật lý. Fallback: baseline thô kèm phân tích lỗi, không thay FFT bằng formant.
2. **BT2**: khóa MFCC13 convention trước, giữ K1 và K2–5 đúng đề. Fit scaler ở fold train, centroid theo class trên stable frames; kiểm tra weighting vì utterance dài đóng góp nhiều frame. Không per-utterance mean normalization trước utterance mean. Giảm ảnh hưởng rìa và gain là ứng viên có căn cứ hơn tăng K vô hạn. Fallback K1 mean templates để đối chiếu, không thay yêu cầu K2–5.
3. **BT3**: dùng GMMHMM diag thật, left-right với start/trans khởi tạo tường minh; ưu tiên1mixture để kiểm chứng hội tụ trước; temporal initialization, covariance/weight prior để chống collapse, lengths bắt buộc. So full-crop và middle-third trên cùng grouped folds khi biên đã kiểm. Vẫn phải hoàn tất27cfg theo đề ở Phase01, không dùng demo98.8095% làm mục tiêu bài thi. Fallback sửa init/floor hoặc model đơn giản hợp lệ; báo fail cấu hình nếu không fit, không đổi lớp dữ liệu để làm đẹp số.
4. **BT4**: dữ liệu hiện đã đủ train, không còn phải xin link. Parser ghép numeric suffix với code VC và UnicodeNFC; giữ toàn speech với margin/hysteresis bảo vệ phụ âm yếu và pause nội bộ. Bắt đầu3states/1mixture, temporal init+diag priors như smoke, rồi dải states dựa độ dài/âm vị trên train; chỉ tối đa3mixtures theo đề. Fallback cùng topology ít states/1mixture, không crop1/3 giữa. VC0522 âm tiết củng cố lý do không dùng một state count theo định nghĩa “đơn âm” cho mọi label.

Fold đề xuất đã lưu `proposed_vowel_folds.csv`:5fold theo28 speaker, số val file30/30/30/25/25; mọi class cân bằng trong fold vì mỗi speaker đủ5. Word5fold theo20 speaker, mỗi fold4speaker×52=208val. Đây là mapping gợi ý train-only, chưa khóa sau xác nhận split. Tất cả scaling/calibration/KMeans/HMM và augmentation fit chỉ fold train. Không fit bằng full train rồi dùng CV features đã học. Khi refit final mới fit trên toàn train; lưu seed/config/lengths/predictions/failure nguyên vẹn.

Biến thể noise20/10/0dB chỉ là thí nghiệm phụ có seed/noise realization chung trên train-validation; không chạy ở Phase00. Nếu thêm confidence margin không thay đầu ra closed-set bắt buộc. Không tạo hệ thống/camera/mic hay nộp bài trong phase này.

## 8. Bàn giao, lệnh và công việc còn lại

Báo cáo tự chứa số liệu/khuyến nghị; AI tiếp theo có thể xây kế hoạch mà không đọc audio trước. Các raw artifact cần khi triển khai:

- `phase00_status.json`: trạng thái, blockers, next actions.
- `source_inventory.md`, `workspace_inventory.json`, `logs/environment.json`, `environment_freeze.txt`: nguồn/môi trường.
- `manifests/train_vowels.csv`, `manifests/train_words.csv`, `manifests/reference_audio.csv`, `manifests/test_vowels_integrity.csv`, `manifests/word_labels.csv`: mapping/decode/hash.
- `train_summary.csv` (vowel), `word_train_summary.csv`, `train_summary_all.csv`, `middle_region_sanity.csv`, hai nominal occupancy CSV, `test_integrity.json`: số liệu đầy đủ.
- `manifests/manual_review_train.csv` và `manifests/manual_review_words.csv`:15+15 utterances khó, chưa có biên chuẩn. Không gọi heuristic là nhãn thật.
- `reference_runs.md`, `scripts/`, `reference_code/*.patch`, `logs/` và `figures/`: code/command/log/plots; `artifact_index.json` có path/size/SHA256, `logs/artifact_verification.json` ghi kiểm tra cuối.

Lệnh audit theo thứ tự ở `README.md`; các script chạy từ workspace root. Demo patched chạy từ hmm_work, `run_instrumented.py`; giữ nguyên upstream. `targeted_checks.py` chạy thêm numeric example/nearest interpolation, `word_smoke.py` dùng cho recovery có mục tiêu mà không re-audit toàn dataset. Downloader chỉ lấy files từ listing train chính thức đã kiểm, không ghi đè dữ liệu gốc.

{table(['ID','Status','Việc cần trước Phase01'],[[b['id'],b['status'],b['reason']+' '+b['required_action']] for b in blockers])}

Phase00 hoàn thành trong phạm vi audit và các chạy khả thi, có đầy đủ bằng chứng và blocker cho tái lập gốc. `phase01_ready=false` phản ánh các quyết định trên, không có nghĩa chưa tải được train BT4. Không sửa dữ liệu gốc, không sửa snapshot tham chiếu, không push GitHub, không chạy grid lớn và không dùng official test để chọn thuật toán.

## Hình khảo sát tiêu biểu

![Phân bố train nguyên âm](figures/train_distributions.png)

![Phân bố train từ](figures/word_train_distributions.png)

![MFCC và PCA train](figures/train_mfcc_distribution.png)

![Cùng tín hiệu train narrow/wide](figures/frequency_lab.png)

![Convergence GMM-HMM vowel smoke](figures/gmmhmm_smoke_convergence.png)

![Convergence GMM-HMM word recovery](figures/word_gmmhmm_convergence.png)
'''
 # Inline all labels so another AI can plan without reading separate data files.
 labels=list(csv.DictReader((P/'manifests/word_labels.csv').open()))
 label_table=table(['Code','Từ','Code','Từ'],[[labels[i]['label_id'],labels[i]['label_raw'],labels[i+26]['label_id'],labels[i+26]['label_raw']] for i in range(26)])
 report=report.replace('### 4.3 Cách đo và giới hạn chất lượng tín hiệu', 'Danh mục nhãn train chính thức (join bằng code):\n\n'+label_table+'\n### 4.3 Cách đo và giới hạn chất lượng tín hiệu')
 deltas=[z['history_total_log_likelihood'][-1]-z['history_total_log_likelihood'][-2] for z in ws]
 report=report.replace('Không dùng test chọn sửa này.', f"Word recovery dừng do monitor nhìn thấy data-LL giảm nhẹ: Δ cuối mix1={deltas[0]:.8f}, mix2={deltas[1]:.8f}; đây là PASS tính hữu hạn/serialization, **chưa chứng minh hội tụ tối ưu**. Không dùng test chọn sửa này.")
 report=report.replace('Chạy một fold pilot trước ma trận đầy đủ,', f"Phép nhân minh họa675×runtime vowel cho {675*min(z['fit_seconds'] for z in vr):.1f}–{675*max(z['fit_seconds'] for z in vr):.1f}s;3900×runtime word cho {3900*min(z['fit_seconds'] for z in ws):.1f}–{3900*max(z['fit_seconds'] for z in ws):.1f}s. Hai khoảng này **không phải dự báo bảo đảm hoặc runtime đo full CV**. Chạy một fold pilot trước ma trận đầy đủ,")
 report=report.replace('Fold train còn khoảng80% utterance,', 'Với word, support nominal thấp nhất qua52labels ở7states×3mixtures là60.52frame/state-mixture và1.652tham số emission/lớp. Fold train còn khoảng80% utterance,')
 # Improve readability without modifying code/config identifiers or raw metrics.
 schema_text="""### 4.0 Schema manifest và quy tắc chọn mẫu

Các manifest có cùng trường bắt buộc: `file_id, relative_path, split, speaker_id, label_id, label_raw, sample_rate, channels, subtype, n_samples, duration_s, sha256, decode_status, peak, rms, clipping_ratio, dc_offset, silence_ratio_est, notes`. `relative_path` tính từ workspace root. Test integrity để trống peak/RMS/clipping/DC/silence; reference speaker chưa biết ghi UNKNOWN. SHA256 trong CSV là hash byte file, PCM canonical hash được tính riêng trong integrity/audit. `train_summary.csv` thêm speech start/end, span, raw/trim/middle frame counts, SNR proxy, internal inactive frames; words có summary riêng và file gộp `train_summary_all.csv`.

Vowel minh họa chọn hai file đầu theo đường dẫn sắp xếp cho mỗi nhãn (10 file, không theo accuracy); word chọn speaker A và tám chỉ số cố định đã ghi. Danh sách review là thứ tự clipping/silence cao rồi thêm middle ngắn, chỉ để ưu tiên nghe, không gắn nhãn lỗi chắc chắn. Mọi file khó vẫn nằm trong manifest/fold.

"""
 report=report.replace('### 4.1 Nguyên âm',schema_text+'### 4.1 Nguyên âm')
 replacements={'trong52':'trong 52','không quá20':'không quá 20','mỗi speaker52':'mỗi speaker 52','mỗi lớp20':'mỗi lớp 20','mỗi nhãn28':'mỗi nhãn 28','mỗi speaker train có đúng5':'mỗi speaker train có đúng 5','frame30ms':'frame 30 ms','hop10ms':'hop 10 ms','20 speakers':'20 speakers','train20 speakers':'train 20 speakers','source9':'source 9','trước Phase01':'trước Phase 01','ở Phase01':'ở Phase 01','Phase00':'Phase 00','Phase01':'Phase 01','speakerA':'speaker A','states3':'states 3','states5':'states 5','mixtures1':'mixtures 1','mixtures1–3':'mixtures 1–3','D13':'D=13','D39':'D=39','MFCC13':'MFCC 13','MFCC39':'MFCC 39','train167/test84':'train 167/test 84','word5fold':'word 5 folds','Word5fold':'Word 5 folds','theo28 speaker':'theo 28 speaker','theo20 speaker':'theo 20 speaker','noise20/10/0dB':'noise 20/10/0 dB','sách1D':'sách 1D','2D GMM seed42':'2D GMM seed 42','trên10 train':'trên 10 train','0/10 thiếu3':'0/10 thiếu 3','52labels':'52 labels','27cfg':'27 cấu hình','15cfg':'15 cấu hình','3.900fits':'3.900 fits','675fits':'675 fits','20iter':'20 iter','50–100iter':'50–100 iter','Khởi tạo':'Khởi tạo','start state0':'start state 0','2 âm tiết':'2 âm tiết','VC0522':'VC052 có 2','26mel':'26 mel','frame480/hop160':'frame 480/hop 160','frame480':'frame 480','hop160':'hop 160'}
 for old,new in replacements.items():report=report.replace(old,new)
 (P/'PHASE_00_REPORT.md').write_text(report)
 # Concise companion reports, no independent numbers diverging from summary
 (P/'data_audit.md').write_text('# Data audit\n\nNguồn số liệu và diễn giải đầy đủ: [PHASE_00_REPORT.md](PHASE_00_REPORT.md), mục4.\n\n## Vowel train\n\n'+quant(a['quantiles'])+'\n## Word train\n\n'+quant(w['quantiles'])+'\n## Integrity và schema\n\n'+json.dumps({'vowel_train':{k:a[k] for k in ['n_files','n_speakers','labels','decode_failures','clipped_files','missing_pairs','repeated_pairs']},'word_train':{k:w[k] for k in ['n_files','n_speakers','n_labels','decode_failures','clipped_files','missing_pairs','repeated_pairs','schema']},'test_integrity':t,'supplement':s},ensure_ascii=False,indent=2)+'\n')
 (P/'reference_runs.md').write_text(f'''# Reference runs thực tế

Mọi lệnh từ workspace root trừ ghi chú cwd. Seed42, BLAS1thread. Version/OS xem `logs/environment.json`. Chi tiết cấu hình/diễn giải trong report mục5. PASS phải đọc cùng scope, không đồng nghĩa untouched reproduction.

| Run | Command | Input | Status | Output / lỗi |
|---|---|---|---|---|
| Clone ban đầu | `git clone https://github.com/tunghia1890/101_HMMSpeechRecognition.git preflight/reference_code/upstream_hmm` | URL slide17 | FAIL network, resolved | `logs/repo_clone.log` DNS |
| Clone network-enabled | cùng command, network permission | URL slide17 | PASS | `logs/repo_clone_network.log`; commit fa1eee5b41eca1f9bf07f5f6b2c42e3edf99875f |
| Dependency install | `preflight/.venv/bin/python -m pip install hmmlearn librosa` | PyPI | PASS after network retry | `dependency_install.log`, `dependency_install_network.log` |
| Data audit | `OPENBLAS_NUM_THREADS=1 preflight/.venv/bin/python preflight/scripts/audit.py` | vowel train / test integrity / demo source | PASS | `logs/audit.log`, audit_results, manifests |
| R1–R4 + vowel GMMHMM | `OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/private/tmp/xltn_numba preflight/.venv/bin/python preflight/scripts/reference_checks.py` | train substitutes + synthetic | PASS ports/sanity;2D SYNTHETIC_ONLY | `logs/reference_checks.log`, `reference_results.json`, figures |
| Extra integrity/feature survey | `... preflight/.venv/bin/python preflight/scripts/supplement.py` | train vowel only | PASS | `logs/supplement.log`, near-duplicate/middle-region/feature NPZ |
| R5 untouched copy | `../../.venv/bin/python hmm_train.py` cwd hmm_work | repo251WAV | FAIL | `logs/hmm_original_attempt.log`, librosa positional TypeError |
| R5 API-only | same command after keyword patch | repo251WAV | FAIL | `logs/hmm_compatibility_run.log`, transition row sum0 |
| R5 init + API patched | `OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/private/tmp/xltn_numba ../../.venv/bin/python run_instrumented.py` cwd hmm_work | repo167train/84test | PASS patched | `logs/hmm_patched_run.log`, `hmm_patched_results.json`; {100*h['accuracy']:.4f}% |
| BT4 listing/download | Google Drive connector list root/train/A–T; `preflight/.venv/bin/python preflight/scripts/download_words.py` network permission | official exam train only | PASS1040/1040 | `logs/word_drive_listing.json`, `word_download.log`, `word_download_results.json` |
| Word audit + initial GMMHMM | `OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/private/tmp/xltn_numba preflight/.venv/bin/python preflight/scripts/word_audit.py` |1040word train /1class smoke | audit PASS;initial mix2 FAIL | `logs/word_audit.log`, `word_smoke_initial_failure.log`, `word_audit_results.json` |
| Word targeted recovery | same env `preflight/.venv/bin/python preflight/scripts/word_smoke.py` |20sequences VC001 | PASS both mix1/2 | `logs/word_smoke_recovery.log`, `word_smoke_results.json`; priors+temporal init |
| Exact numeric MML / interpolation | `OPENBLAS_NUM_THREADS=1 preflight/.venv/bin/python preflight/scripts/targeted_checks.py` | supplied7numbers + train vowel | PASS numeric example; no original lab audio | `logs/targeted_checks.log`, `targeted_results.json`, `vus_interpolation.npz` |
| Final validation | `preflight/.venv/bin/python preflight/scripts/verify_artifacts.py` | delivered artifacts | see final log | `logs/artifact_verification.json` |

`MPLCONFIGDIR=/private/tmp/xltn_mpl` cũng đặt cho demo; audit scripts tự dùng preflight/.mpl. Các `...` ở bảng là viết tắt hai biến env ghi đầy đủ ở hàng trên, không phải command copy-paste; README có lệnh đầy đủ.

## Lịch sử thay đổi

1. `reference_code/librosa_keyword.patch`: chỉ đổi positional `y,sr` thành keyword `y=y,sr=sr` trong bản sao preprocessing. Không đổi MFCC convention.
2. `reference_code/hmm_initialization.patch`: bỏ probability-valued priors sai mục đích, gán startprob_/transmat_ trước fit. Giữ GaussianHMM9states/n_iter300,split/features nguồn. `run_instrumented.py` thêm timer, prediction và JSON metrics; original evaluation print tích lũy được giữ nguyên để truy vết.
3. `reference_code/word_smoke_recovery.patch`: sau khi audit thành công nhưng benchmark mix2 NaN, tách smoke thành `word_smoke.py`, temporal initialization và priors tường minh. Không chạy lại toàn audit chỉ để sửa benchmark. Khi chạy word_audit hiện tại nó sẽ gọi smoke đã sửa.
4. R1 `.m` completion/Python port: đổi wavread→audioread, frame count và last-frame loop nhất quán; chọn các if-condition còn trống và categorical nearest. Không có MATLAB nên .m NOT_RUN.
5. R2 port: frequency bins rfftfreq, floor log silence; IIT native10ln lưu tách biệt20log10; chỉ helper/windows, không khẳng định chạy toàn script Scilab có biến yy thiếu.

## Benchmark một lớp

{bench}

Runtime là fit-only sau features/init; init KMeans ngoài timer word, không gọi end-to-end. Có fixed topology, lengths, decode/save-load checks. Initial word mix2 failure được giữ, không biến FAIL thành PASS bằng xóa log. Official BT1–4 accuracy NOT_RUN; demo repo không là test bài thi. Mẫu lab thiếu được ghi BLOCKED, synthetic/substitute không được gắn nhãn tái lập input gốc.
''')
 print('Built report/status/companion reports from executed evidence')
if __name__=='__main__':main()
