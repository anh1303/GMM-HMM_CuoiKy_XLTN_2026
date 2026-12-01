"""Write report/status/tracker from executed Phase01 artifacts, without training."""
from pathlib import Path
import numpy as np,collections,datetime,zipfile,xml.etree.ElementTree as ET
from xltn.artifacts import *

ROOT=Path.cwd();RUN=Path('experiments/phase01/phase01_v2');OUT=ROOT/RUN;REPORTS=ROOT/'reports/phase01';REPORTS.mkdir(parents=True,exist_ok=True)

def table(head,rows):return '| '+' | '.join(head)+' |\n| '+' | '.join(['---']*len(head))+' |\n'+''.join('| '+' | '.join(str(v) for v in row)+' |\n' for row in rows)
def pct(x):return f'{100*x:.2f}%'
def main():
 cfg=read_json(OUT/'resolved_config.json');data=read_json(OUT/'data_contract.json');summary=read_json(OUT/'segmentation_summary.json');pilot=read_json(OUT/'pilot_summary.json');health=read_json(OUT/'pilot_model_health.json');pairs=read_json(OUT/'contributions/paired_summary.json');abl=read_json(OUT/'contributions/D1_validation_summary.json');reviews=read_csv(OUT/'review/review_annotations.csv');runtime=read_csv(OUT/'contributions/segmentation_runtime_review.csv');comp=read_csv(OUT/'contributions/D1_component_ablation_review.csv');raw=read_csv(OUT/'segmentation_results.csv');prov=read_json(OUT/'provenance.json');protected=read_json(OUT/'immutability_check.json');doc=next(ROOT.glob('docs/K23*.docx'));get=lambda ds,de,re:next(r for r in summary if (r['dataset'],r['detector'],r['region'])==(ds,de,re))
 inputs={str(p.relative_to(ROOT)):sha256(p) for p in [ROOT/'plan/MASTER_EXPERIMENT_PLAN.md',ROOT/'preflight/PHASE_00_REPORT.md',ROOT/'preflight/phase00_status.json',doc]};write_json(REPORTS/'phase01_source_inputs.json',dict(current_source_hashes=inputs,plan_update='Section15 appended per user during Phase01; earlier requirements retained',environment=prov['environment'],code_content_sha256=prov['code_content_sha256'],runner_sha256=prov['runner_sha256']))
 # New phase report output only, never refresh Phase00 source extracts.
 with zipfile.ZipFile(doc) as z:
  rr=ET.fromstring(z.read('word/document.xml'));ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'};exam='\n'.join(''.join(t.text or '' for t in p.findall('.//w:t',ns)) for p in rr.findall('.//w:p',ns))
 (REPORTS/'phase01_exam_text.txt').write_text(exam)
 segtable=table(['Tập','Detector / region','N','Median span s','Frames min/med/max','Median activity proxy','<50% active','Fallback detector/region'],[[r['dataset'],r['detector']+' / '+r['region'],r['n_files'],f"{r['span_s_median']:.4f}",'/'.join(f'{x:g}' for x in r['frames_min_median_max']),pct(r['activity_fraction_median']),r['below_half_active'],f"{r['detector_fallback_files']}/{r['region_fallback_files']}"] for r in summary])
 pilottable=table(['Tập / D,S,M','Models hợp lệ','Fold0 accuracy','EM fit s','Retry','Stop reasons'],[[f"{r['dataset']} / {r['dimension']},{r['states']},{r['mixtures']}",f"{r['valid_models']}/{r['classes']}",pct(r['metrics']['accuracy']) if r['status']=='PASS' else 'FAIL — incomplete class set',f"{r['fit_only_total_seconds']:.4f}",r['retry_count'],str(r['stopping_reasons'])] for r in pilot])
 valtable=table(['Tập / fold0','Cùng validation N','D0 correct/accuracy','D1 correct/accuracy','Δ pp','Gained / lost','D1 EM fit s'],[[r['dataset'],r['n_validation'],f"{round(r['baseline_accuracy']*r['n_validation'])}/{r['n_validation']} ({pct(r['baseline_accuracy'])})",f"{round(r['proposed_accuracy']*r['n_validation'])}/{r['n_validation']} ({pct(r['proposed_accuracy'])})",f"{r['delta_accuracy_pp']:+.4f}",f"{r['gained']}/{r['lost']}",f"{r['fit_only_total_seconds']:.4f}"] for r in abl])
 failure=[r for r in health if r['status']=='FAIL'];failtable=table(['Class','Trial0 min effective frames','Retry min effective frames','Kết luận'],[[r['label_id'],f"{r['attempts'][0]['min_effective_frames']:.3g}",f"{r['attempts'][-1]['min_effective_frames']:.3g}",r['attempts'][-1]['error']] for r in failure])
 look={(r['file_id'],r['variant']):r for r in comp};compsummary=[]
 for dataset in ['vowels','words']:
  for variant in sorted(set(r['variant'] for r in comp)):
   group=[r for r in comp if r['dataset']==dataset and r['variant']==variant];changed=sum(any(abs(float(r[k])-float(look[(r['file_id'],'D1_default')][k]))>1e-8 for k in ['start_s','end_s']) for r in group);compsummary.append(dict(dataset=dataset,variant=variant,n=len(group),changed_boundaries=changed,mean_active_fraction=float(np.mean([float(r['active_fraction']) for r in group]))))
 write_json(OUT/'contributions/component_ablation_summary.json',compsummary)
 comptable=table(['Tập','Variant','Review N','Biên đổi so D1 default','Mean activity proxy'],[[r['dataset'],r['variant'],r['n'],r['changed_boundaries'],pct(r['mean_active_fraction'])] for r in compsummary])
 runtime_summary=[]
 for dataset in ['vowels','words']:
  group=[r for r in runtime if r['dataset']==dataset]
  for key in ['time_features_ms','D0_ms','D1_ms','D2_vowel_algorithm_ms']:
   values=[float(r[key]) for r in group if r[key]!='']
   if values:runtime_summary.append(dict(dataset=dataset,stage=key,n=len(values),median_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95))))
 write_json(OUT/'contributions/runtime_summary.json',runtime_summary)
 runtable=table(['Tập','Stage','Review N','Median ms','p95 ms'],[[r['dataset'],r['stage'],r['n'],f"{r['median_ms']:.4f}",f"{r['p95_ms']:.4f}"] for r in runtime_summary])
 examples=read_csv(OUT/'contributions/error_examples.csv');exampletable=table(['Tập','Kết quả','File','True','D0→D1'],[[r['dataset'],r['outcome'],r['file_id'],r['true_label_id'],r['D0_prediction']+'→'+r['D1_prediction']] for r in examples])
 report=f'''# PHASE 01 — Pipeline DSP dùng chung và phân đoạn thích nghi

Ngày 01/12/2026. Run nghiệm thu: `{RUN}`. **Hoàn thành hạ tầng và thực nghiệm giới hạn Phase 01; chưa có winner 5-fold hoặc official-test result.** D0 là baseline đúng contract; D1/D2 là ứng viên. Một cấu hình stress GMM-HMM từ thất bại có chủ đích được lưu đầy đủ, không phải lỗi bị bỏ qua.

## 1. Kết quả chính và quyết định

Pipeline chạy đủ **140 vowel train + 1.040 word train**, không bỏ mẫu clipping/outlier, không đọc 70 WAV official vowel test. Đã tạo {data['cache_entries']} cache entries full-crop MFCC39, {len(raw)} dòng detector/region, {data['deterministic_checks']} kiểm tra lặp detector/region cho toàn train, và **56 review records**. {protected['phase00_files_checked']} file bằng chứng Phase 00 được fingerprint trước/sau; không đổi hoặc thêm file trong phạm vi bảo vệ (không tính venv/.git/runtime cache). Manifest/fold cũ giữ nguyên.

D1 giảm các crop vowel nhiễm inactive theo proxy, nhưng **vowel HMM nhẹ fold0 giảm 26/30→24/30**. Word HMM cùng topology nhẹ tăng **79/208→90/208**. Không thể dùng proxy hoặc một fold để khẳng định cải tiến chung; D0 được giữ, D1 word là ứng viên đáng kiểm tiếp, D1 vowel chưa được chọn. D2 cải thiện tiêu chí activity/flux mà chính nó tối ưu; **chưa đo accuracy downstream D2**, nên không gọi là gain nhận dạng.

Pilot nặng word D39/S7/M3 chỉ47/52 lớp hợp lệ sau5 deterministic retries; cả cấu hình FAIL. Không dùng47 lớp còn lại để báo accuracy đẹp hơn. Các kết quả âm, sample gained/lost, failure và trade-off được đưa vào [CONTRIBUTION_TRACKER.md](../CONTRIBUTION_TRACKER.md). Master Plan đã bổ sung §15 theo yêu cầu mới: Problem → Root cause → Solution → Before/After → Ablation → Trade-off → Conclusion, giữ toàn bộ yêu cầu trước đó.

## 2. Nguồn sự thật, dữ liệu và trạng thái split

Đã đọc Master Plan v1.0, báo cáo/status/README/source inventory Phase 00 và DOCX mới nhất. DOCX SHA256 `{inputs[str(doc.relative_to(ROOT))]}`; có link BT4 và yêu cầu dùng train để hiệu chỉnh, MFCC39 ở BT4. Trích riêng vào `phase01_exam_text.txt`, không ghi đè source_extracts Phase 00. Source hashes/env/code/runner hashes ở [phase01_source_inputs.json](phase01_source_inputs.json); provenance đầy đủ tại run.

Người dùng cho phép phát triển/CV trên140 train vowel tạm, namespace `vowel_provisional`; split mismatch140/70 so với105/105 chỉ chặn official-test/final sign-off. Không chuyển mẫu, không chờ B01 để làm BT4. Word namespace `words_train`,1.040 mẫu A–T×52; TextLabels parse đúng code VC001..VC052, NFC, join numeric suffix, không dựa thứ tự ô. Chưa xác minh từng transcript bằng nghe; chưa sửa nhãn.

5 folds được tái dùng nguyên mapping Phase 00: vowel val30/30/30/25/25, word208 mỗi fold. Không tách ngẫu nhiên theo file. Mỗi fold train chứa đủ5/52 labels; ID speaker-disjoint, không khẳng định roster người thật đã xác minh. Input train byte-hash được so với manifest sẵn có khi chạy, không lặp audit signal/duplicates. File `train_word_0691` clipping nhẹ vẫn ở cả feature cache và fold.

## 3. Mã đã triển khai và phần tái sử dụng

`src/xltn/` gồm data, dsp, segmentation, features, config, evaluation, acoustic, artifacts, visualization và CLI. `pyproject.toml` khai báo package; `requirements.lock` pin dependency trực tiếp, tái dùng venv Phase 00, không cài/sửa package toàn hệ thống. Clean-env release chưa chạy ở phase này; môi trường actual: {prov['environment']['python']}, {prov['environment']['platform']}, BLAS/OMP1thread, seed42.

- **data:** train-only manifest/hash validation; TextLabels DOCX/table→map; filename case/padding, speaker-prefix validation; explicit fail invalid audio; downmix/resample_poly chỉ nếu bật, mặc định từ chối sr/channels khác contract.
- **dsp:** promote framing/STE/MA/ZCR từ audit Phase 00 thành pure functions, bỏ I/O/plot side effects. Test promotion so đúng boundary, E/MA/ZC và MFCC static trên một train input bằng chính function cũ được trích AST, không chạy lại lab suite. FFT full N magnitude sẵn dùng BT1.
- **segmentation/features:** D0/D1/D2, original timestamps, full-speech MFCC39 cache rồi slice static/delta/region, FFT on demand. Cache này là MFCC deterministic, chưa lưu toàn bộ FFT512/1024/2048; BT1 có thể dùng API FFT và bổ sung cache phù hợp ở Phase02.
- **evaluation:** grouped fold access, reusable prediction schema, accuracy/macro-F1/recall/failure, confusion rows=true/cols=pred + FAIL, pooled OOF và fold mean±sampleSD; sampleSD None khi chỉ một fold. Unknown truth không có accuracy giả; FAIL giữ trong denominator; label-order tie break. Ranking rule giữ đúng plan.
- **acoustic:** limited pilot adapter, không full-grid orchestrator. Temporal initialization, real GMM mixtures, learned masked transitions, priors + M-step floor, logs actual state/mixture occupancy, decode/save-load. Dùng private E/M hooks của hmmlearn0.3.3, pin version và focused integration test.

CLI thực có `phase01`, `validate`, `evaluate`; chưa hứa có `cv/fit/predict` toàn BT1–BT4. Models pilot nằm experiments, không export final models vào models/. Không tạo app/product UI. Review HTML là tài liệu tĩnh, không JS/server, để nghe train và xem figure.

## 4. Quy ước đã khóa và khác biệt có chủ đích với Phase 00

Config [dsp_baseline.json](../../configs/dsp_baseline.json), candidates [dsp_candidates.json](../../configs/dsp_candidates.json), version `{cfg['version']}`:

| Thành phần | Quy ước |
|---|---|
| Audio | mono float64 16 kHz; không resample audio hiện có; DC remove trên crop trước MFCC |
| Framing |30ms=480,hop10ms=160,Hamming symmetric; complete frames,no center; short nonzero explicit pad1frame + flag |
| STE/MA | mean(windowed²),mean(abs(windowed)); db=10log10(max(STE,1e-12)) |
| ZCR |0.5 sum abs(diff(sign(frame))); sign(0)=0; xuất count và rate=count/479, không trộn thang |
| FFT | abs(fft) đầy đủ N512/1024/2048; không complex Euclidean; zero padding không tăng resolution vật lý |
| MFCC |preemphasis.97 liên tục trước frame; power không chiaN;FFT512;26 HTK continuous mel triangles0–8000,no area norm;ln floor1e-12;DCT-II ortho;13 incl c0 |
| Library contract |librosa mel và DCT qua custom power spectrum; không dùng mặc định frontend rồi khẳng định tương đương |
| Dynamic |delta order1/2,width9,nearest;D13/static,D26/static+delta,D39/static+delta+delta2 |
| Region |delta trên **full speech crop** rồi slice; frame grid neo crop start, chỉ frame nằm trọn middle-third; D2 giữ đúng số frame đối chứng |
| Scaling |BT1/BT2 raw baseline không CMVN; HMM một StandardScaler chung fit mọi class **fold train**, không fit từng class hoặc val |
| Timestamp |half-open [start,end), sample offsets gốc; không nối bỏ pause bên trong word |

Middle-grid mới có thể ít hơn một frame so với crop middle rồi reframe độc lập trong Phase00: median vẫn33 nhưng min8 thay9, max98 thay99. Đây là versioned convention nhằm dùng delta full-speech-context; không trộn cache cũ hoặc sửa số Phase00. Chưa có real train cần short-frame fallback. Config validator từ chối c0/normalization/window/center/convention không hỗ trợ; thay convention phải version.

## 5. Problem → Solution → Before/After: phân đoạn

### C01 — Adaptive D1

**Problem:** D0 lấy first/last frame active nên spike/noise rìa kéo span dài. Trong pipeline grid mới, D0 full vowel có66/140 crop với active fraction<0.5; Phase00 phát hiện16 middle nhiễm inactive theo cách đo cũ. **Root cause:** ngưỡng utterance-local không kiểm tra continuity/duration; chưa có boundary GT để khẳng định mọi rìa bị sai.

**Solution:** giữ high=max(p10+6,peak−35), low=high−3dB; high-run≥3 frame làm seed, mở rộng trong low-threshold islands; giữ island có support≥60ms, lấy span first–last island rồi padding20ms vowel/40ms word; không xóa internal pause. Min60ms được thêm sau kiểm thử synthetic: một impulse xuất hiện ở3 frame do overlap, nên high-run3 đơn độc không bỏ được spike. Đây là bằng chứng synthetic về cơ chế, không coi là accuracy trên speech. Không bật ZCR-high đơn độc; guard phụ âm đợi human review.

Nếu không có run: D0 fallback; quá ngắn: D0 rồi full audio có flag. All-zero/nonfinite explicit FAIL. D1 thực tế0 detector fallback ở cả hai dataset. **Không mặc định crop ngắn hơn hoặc activity fraction lớn hơn là biên tốt hơn.** Padding có thể cần để giữ phụ âm dù làm giảm activity proxy.

### C02 — Stable D2 cho vowel

L2-normalized rFFT magnitude512, flux norm2 giữa frame kề; candidate contiguous dài đúng số frame middle; activity≥80%; score median internal flux + inactive fraction; tie sớm nhất. Không dùng nhãn vowel. Không candidate thì fallback middle (D0:22/140;D1:12/140). Đã kiểm từng file same-frame-count trong hai contrast, không lấy vùng ngắn/silent để làm đẹp flux. D2 không áp vào words.

{segtable}

D0+middle→D0+D2: median activity{pct(get('vowels','D0','middle')['activity_fraction_median'])}→{pct(get('vowels','D0','D2')['activity_fraction_median'])}, dưới50% active15→3;72/140 tăng proxy, không file giảm theo activity trong run này. Median-of-deltas flux khác delta-of-medians; paired CSV lưu từng mẫu để tránh đánh đồng. Vì activity/flux nằm trong objective chọn vùng, đây là kiểm tra hoạt động thuật toán, không bằng chứng nhận dạng. D1+D2 là contrast phụ, không gộp gain với D0→D1 khi số frame đã đổi.

### Validation Before–After thực tế cho D1

Chỉ một fold0 đã định trước, cùng train/val IDs, cùng D/S/M/priors/topology/iteration budget. D0 models/cache đã chạy được reuse; D1 refit dependent features/scaler/models từ cùng fold train. Vowel D13/S3/M1; word D39/S3/M1. Không đổi threshold để chạy lại sau thấy accuracy.

{valtable}

Vowel giảm6.67pp, word tăng5.29pp. Không chọn default dựa một fold; giữ cả negative và positive. Macro-F1, failure, full predictions, normalized scores/top2/margin và confusion của từng run đều lưu. Không diễn giải chênh này là independent unbiased generalization. Không bootstrap/CI từ30/208 file coi độc lập; chưa làm5fold so sánh.

![Paired validation Before–After](../../{RUN}/contributions/C01_D1_validation_before_after.png)

![Paired proxy D1, mọi mẫu kể cả xấu đi](../../{RUN}/contributions/C01_D1_before_after.png)

![Paired D2 vs middle, cùng số frame](../../{RUN}/contributions/C02_D2_on_D0_before_after.png)

### Ablation và ví dụ đối chứng

Leave-one-component-out trên review subset cố định20 vowel +36 words, không train thêm model hoặc tune threshold: bỏ padding, bỏ hysteresis, bỏ min-island-duration, bỏ cả high-run+min-duration. Hai thay đổi cuối có interaction; không giả là tách hoàn toàn độc lập. So cùng file/axes; chỉ đo sensitivity proxy, **chưa có downstream accuracy riêng từng thành phần**.

{comptable}

Không padding làm activity proxy cao hơn có thể đơn thuần do cắt rìa speech yếu; không chọn nó từ proxy. Bỏ min-island-duration không đổi biên20 vowel review và chỉ đổi2/36 word: chưa có chứng cứ mạnh thành phần60ms giúp speech thật, dù synthetic impulse cần nó. Bỏ run filter đổi nhiều biên và hạ activity mean trên review, vẫn không thay biên GT.

Chọn ví dụ validation theo quy tắc lexicographically-first gained và lost, mỗi dataset; không chỉ chọn trường hợp thành công:

{exampletable}

Figure waveform/spectrogram/STE/MA/ZCR/boundaries ở `contributions/error_examples/`, source list `error_examples.csv`. Một hình chứa D0/D1 trên cùng audio/time/frequency scale. Review chưa điền nên chưa kết luận lost vowel do mất đuôi hay đổi c0; đó chỉ là giả thuyết cần nghe.

### Trade-off runtime phân đoạn

Một warm pass trên review subset, tách time_features khỏi detector, không tính IO/plot/MFCC. Không rerun model để đo. D2 timing chỉ vowel. Timings máy này, subset có hard-case bias, không là latency end-to-end.

{runtable}

## 6. Pilot GMM-HMM và rủi ro suy biến

4 baseline configs một fold, đủ tất cả labels, không grid: vowel D13/S3/M1 vàD39/S5/M3; word D39/S3/M1 vàD39/S7/M3. D0 full speech. Hai lightweight D1 counterparts chỉ phục vụ paired detector ablation ở trên. Baseline pilot caches, predictions và bundle được giữ để tái dùng khi config/hash trùng phase sau; nếu grid sau chọn middle thay full thì không tự gọi full pilot là ô grid tương đương.

Start0 cố định; self.6/next.4 init, final absorbing; update transition theo mask, normalize; backend forward sum over end states, không bắt buộc kết thúc state cuối; Viterbi chỉ decode check. Every fit/score batch truyền lengths. Scaler chung fold-train all labels; D39 scaler độc lập từng coefficient nên sliceD13 không dùng val statistics.

Temporal bins→KMeans state init; mean/cov/weights explicit/init_params empty; diag;weights_prior1.01,means_weight.001,covars_prior0,covars_weight.01;variance_floor.001 sau mỗi M-step. Log aligned tại model sau0..50 EM updates: totalLL,LL/frame,cov min/mean,weight,state and mixture effective frames. MAP penalty không tính, không gọi dataLL là penalized objective. Dừng `map_parameter_stable` nếu abs ΔLL/frame≤1e−4 và max parameter change≤.001 đủ3 vòng; cap50 khác convergence. Near-zero component<1 effective frame là FAIL; support<D là warning. Một retry cùngD/S/M tăngregularization×10, không giảm số mixture rồi gọi thành công.

{pilottable}

Hai configs vowel khác D/S/M đồng thời, không dùng86.67→93.33% để chứng minh riêng tăng states/mixtures/derivatives. Toàn5 model vowel stress chạm50updates, min effective component10<D39: hợp lệ numerical nhưng chưa stable/support tốt. Word light52/52 stable, stress valid47 đều có support warning;28 trong47 chạmcap. Các model fail giữ covariance hữu hạn nhưng occupancy gầnzero: **floor chốngNaN không giải quyết được thiếu posterior support**.

{failtable}

Word stress raw metrics accuracy0/failure208/208 biểu diễn **technical failure toàn cấu hình vì thiếu class set**, không phải accuracy của47-class recognizer. Không loại5 lớp hay chỉ đánh giá phần còn lại. Train/inference/init time, process RSS high-water, model health từng class và mọi attempt ở artifact. RSS macOS là cumulative process bytes, gồm feature/plot/cache, không gọi là peak riêng một model.

Dự toán thô cho các phase sau từ fit-only pilot: BT3 675fits nhân cost bình quân hai configs đã đo khoảng{675*pilot[0]['fit_only_total_seconds']/5:.1f}–{675*pilot[1]['fit_only_total_seconds']/5:.1f}s; BT4 3900fits khoảng{3900*pilot[2]['fit_only_total_seconds']/52:.1f}–{3900*pilot[3]['fit_only_total_seconds']/52:.1f}s. Bao gồm retry trong stress cost, chưa IO/features/CV scoring/refit/variants; **không phải thời gian full grid đã đo hoặc bảo đảm**. Không tự tăng cap100/auto chạy grid trong phase này. Trước grid xử lý policy support/recovery, ghi FAIL công khai nếu vẫn collapse.

## 7. Review package và phần chưa xác minh

Tại `{RUN}/review/`: `review_annotations.csv`, selection JSON, 56 PNG/SVG và `index.html` có link audio gốc. Thành phần:15 hard+5 ordinary mỗi tập (ordinary seed42, nhãn/speaker đa dạng), thêm8 code từ VC001/008/015/033/035/038/052/034 trênA/B. Tổng56 vì16 label-verification records là bổ sung không trùng20 word review. File clipping nằm trong package.

Điền vào bản sao annotation: manual start/end seconds theo recording gốc, manual_label_verified, reviewer, timestamp, notes. Mọi ô hiện để trống: `manual_review_pending`. Không báo boundary MAE/IoU hoặc label accuracy từ heuristic. Không sửa transcript từ model prediction. Chưa xác minh weak consonant protection, pause phân loại, biên đúng hay GT formant. Cần người dùng review, nhưng không chặn tiếp tục code/CV train-only.

## 8. Kiểm thử, reproducibility và nghiệm thu

9 focused tests: promotion parity, frame/FFT/short handling, impulse/hysteresis/internal pause, D2 equal-length/active, cache invalidation, label/fold/test-manifest guard, metricsfailure/unknowntruth/tie, actual GMMHMM adapter, config validation. Không chạy lại Phase00audit/labs/upstreamdemo. CLI validate và CLI evaluate readback đã chạy trên artifact pilot. Một lỗi hạ tầng attemptv1: runpy nhận Path làm inspect/librosa lazy import fail; sửa `str(path)`, không đổi thuật toán; log giữ ở `phase01_run_initial_failure.log`. Fontconfig/loky không đọc được user cache/physical cores có warning, figure vẫn xuất và đã kiểm tra; không sửa package toàn hệ thống.

Run hashes: code `{prov['code_content_sha256']}`, config `{prov['config_sha256']}`; manifest/fold:

{table(['Dataset','Manifest SHA256','Fold SHA256'],[[d,v['manifest_sha256'],v['fold_sha256']] for d,v in data['datasets'].items()])}

Cache key gồm content+manifest+seg params+feature params+version+code+crop/detector; không chứa learned transforms. Checkpoint run từ chối source/config/input hash khác. First run cache hit{data['cache_hits']}; focused test đã chứng minh second-read hit và config invalidation. Final verifier đọc lại NPZ shape/finite/framegrid, integrity/hash/folds/metrics/prediction denominator, snapshots, model diagnostics, reports/figures; kết quả tại [phase01_acceptance.json](phase01_acceptance.json). Không train lại vì thay figure/report.

Lệnh đã chạy và hướng dẫn đầy đủ trong [README.md](../README.md). Trình tự chính:

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 preflight/.venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_CACHE_DIR=/private/tmp/xltn_numba MPLCONFIGDIR=/private/tmp/xltn_phase01_mpl preflight/.venv/bin/python -m xltn.cli phase01 --run-id phase01_v2
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 preflight/.venv/bin/python scripts/phase01_contributions.py
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 preflight/.venv/bin/python scripts/phase01_segmentation_ablation.py
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 preflight/.venv/bin/python scripts/phase01_error_examples.py
PYTHONPATH=src preflight/.venv/bin/python scripts/build_phase01_report.py
PYTHONPATH=src preflight/.venv/bin/python scripts/verify_phase01.py
```

## 9. Quyết định chuyển phase và giới hạn

Phase01 gate đạt coverage/determinism/finite features/labels/fallback accounting/review package/framework/real pilot. Pilot stress FAIL là kết quả thực nghiệm đã ghi, không che thành PASS model. Status tổng phasePASS nghĩa hoàn thành phạm vi, không mọi model hợp lệ hoặc mọi cải tiến hiệu quả.

- **Giữ D0** cho baseline BT1–BT4. **Chưa promote D1 vowel** vì fold0 giảm; D1 word là candidate cho grouped CV kế tiếp, chưa winner. **D2 candidate** cho BT1/BT2, accuracy NOT_RUN; baseline middle-third vẫn bắt buộc.
- Chốt conventional DSP version đã nêu, không CMVN mean-template. Xác nhận split chính thức do người dùng/GV, development provisional tiếp tục được.
- Human boundary/label review đang pending; không lấy machine boundary làmGT. Đọc các mẫu lost vowel và word gained/lost trước khi thêm threshold options.
- B04 Teams/submission chưa có; release/GitHub quyền theo người dùng, không chặn code. Không commit/push, không public data/pickle/upstream khôngLICENSE.
- HMM stress có5 class fail do support; Phase04/05 phải giữ sameS/M policy, giới hạn retry và không âm thầm bỏ ô/lớp. Toàn grid và5fold selection chưa chạy.
- Các artifact `contributions/*_paired.csv`, component ablation, validation predictions, waveform/confusion/convergence PNG/SVG có thể dùng ngay cho báo cáo/slide theo Problem→Solution→Before/After→Discussion. Không dùng chênh mộtfold hoặc objective proxy để tuyên bố đóng góp đã chứng minh.
'''
 (REPORTS/'PHASE_01_REPORT.md').write_text(report)
 tracker=f'''# Contribution tracker

Cập nhật ngày 01/12/2026, Phase 01. Run: `{RUN}`. Protocol: Master Plan §15. Các ID giữ ổn định qua những phase sau; khi có evidence mới cần giữ lịch sử kết quả và quyết định. Routine code không được xem là cải tiến thực nghiệm. Tất cả kết quả dưới đây là train proxy hoặc validation fold 0; official test chưa chạy.

| ID | Cải tiến | Baseline đối chứng | Quyết định hiện tại |
|---|---|---|---|
| C01 | D1 adaptive segmentation | D0 energy span | Giữ D0. D1 vowel có kết quả âm; D1 word cần kiểm tra tiếp bằng 5 folds. |
| C02 | D2 stable vowel region | Middle-third, cùng detector và số frame | Giữ làm ứng viên; chưa có accuracy downstream. |
| C03 | HMM initialization, regularization và support guard | Lỗi số Phase 00 và các stress configs | Giữ diagnostics; chưa có matched ablation để khẳng định causal gain. |

## C01 — Phân đoạn D1

**Problem:** D0 lấy first/last active frame nên có thể giữ spike và nhiễu rìa. Theo grid Phase 01, 66/140 vowel và 366/1.040 word full crops có activity proxy dưới 50%. Chưa có biên chuẩn để gọi mọi crop đó là sai.

**Root cause:** D0 không kiểm tra continuity/duration. Một impulse tổng hợp có thể phủ ba frame vì overlap L480/H160; điều kiện ba high frames đơn độc chưa loại được nó. Đây là bằng chứng synthetic về cơ chế, không phải kết quả recognition.

**Proposed solution:** High threshold giống D0; low=high−3 dB; high-run ít nhất ba frame; low-island support ít nhất 60 ms; padding 20 ms vowel và 40 ms word. Giữ nguyên pause trong span và fallback có log. Không bật ZCR-high đơn độc.

**Before–After comparison:** Cùng fold 0, train/validation IDs, D/S/M, seed, topology, priors và iteration budget. Chỉ đổi detector và refit các thành phần phụ thuộc; reuse D0 model thay vì train lại.

{valtable}

Train proxy cũng có kết quả trái chiều: vowel activity tăng ở 100/140 mẫu và giảm ở 39/140; word tăng ở 429/1.040 và giảm ở 607/1.040. Median activity word giảm từ {pct(get('words','D0','full')['activity_fraction_median'])} xuống {pct(get('words','D1','full')['activity_fraction_median'])}, dù số crop dưới 50% active giảm từ 366 xuống 141. Lưu toàn bộ paired rows, không chỉ chọn metric thuận lợi.

**Ablation study:** Năm variants trên review subset cố định 20 vowel + 36 word: D1 default, bỏ padding, bỏ hysteresis, bỏ minimum island duration, bỏ cả run filter. Đây là sensitivity theo proxy; accuracy riêng từng thành phần chưa chạy. Bỏ min60ms không đổi biên 20 vowel và chỉ đổi 2/36 word trong review, nên chưa chứng minh giá trị trên speech thật. Hai bộ lọc duration/run có interaction, không giả là đã tách hoàn toàn.

**Trade-off:** Padding có thể bảo vệ phụ âm yếu nhưng thêm inactive frames. D1 thay số frame và chi phí features/fit. EM fit D1 vowel {abl[0]['fit_only_total_seconds']:.4f}s so với D0 {pilot[0]['fit_only_total_seconds']:.4f}s; word {abl[1]['fit_only_total_seconds']:.4f}s so với {pilot[2]['fit_only_total_seconds']:.4f}s. Đây là một lần đo, không có CI. Median/p95 của detector riêng ở runtime_summary; boundary/weak-consonant correctness vẫn chờ annotation.

**Artifact:** [paired train](../{RUN}/contributions/C01_D1_paired.csv), [proxy Before–After](../{RUN}/contributions/C01_D1_before_after.svg), [validation Before–After](../{RUN}/contributions/C01_D1_validation_before_after.svg), [paired validation summary](../{RUN}/contributions/D1_validation_summary.json), [component ablation](../{RUN}/contributions/D1_component_ablation_review.csv), [gained/lost examples](../{RUN}/contributions/error_examples.csv). Confusion/predictions đầy đủ trong các folder D0 pilot và D1_validation. Waveform/spectrogram đối chứng cùng audio, thời gian, trục tần số và reference dB; accuracy bars cùng thang 0–100%.

**Conclusion:** Giữ D0. Không promote D1 vowel sau kết quả 26→24/30. Word 79→90/208 là tín hiệu để kiểm tra 5 folds, chưa là winner hay bằng chứng generalization. Không retune dựa trên một fold rồi gọi đó là kiểm chứng độc lập.

## C02 — Vùng ổn định D2 cho vowel

**Problem:** Middle-third cố định có thể chứa inactive frames hoặc transient; D0-middle có 15/140 mẫu dưới 50% active theo grid mới. Phase 00 ghi 16 theo convention đo cũ; không thay số cũ bằng số mới.

**Root cause:** Vùng speech hữu ích không nhất thiết nằm cân giữa crop bị nhiễm spike hoặc onset lệch. Cơ chế này hợp lý nhưng chưa có GT để xác nhận biên hay độ ổn định acoustic thật.

**Proposed solution:** Chọn cửa sổ contiguous có số frame bằng middle. Tối ưu median internal flux của L2-normalized magnitude spectrum cộng inactive penalty; yêu cầu ít nhất 80% active; tie sớm nhất, fallback middle. Không dùng nhãn vowel, không áp D2 vào words.

**Before–After comparison:** Với cùng D0 detector, median activity {pct(get('vowels','D0','middle')['activity_fraction_median'])}→{pct(get('vowels','D0','D2')['activity_fraction_median'])}; số mẫu dưới 50% active 15→3; median flux {get('vowels','D0','middle')['median_flux_median']:.6f}→{get('vowels','D0','D2')['median_flux_median']:.6f}; same-frame-count 140/140. Fallback 22/140 trên D0 và 12/140 trên D1. Đây là chỉ số có trong objective chọn vùng nên chỉ là sanity evidence; accuracy downstream NOT_RUN.

**Ablation study:** Giữ detector và length để tách thay đổi region selection. Có contrast riêng trên D0 và D1. Flux-only so với activity-only chưa chạy, vì vậy không quy mọi thay đổi riêng cho flux.

**Trade-off:** Thêm spectrum/scan ứng viên, không tăng số frame classifier so với middle. Có thể bỏ transient hữu ích. Runtime trong runtime_summary; chưa có biên/region GT.

**Artifact:** [D0 paired](../{RUN}/contributions/C02_D2_on_D0_paired.csv), [D0 Before–After](../{RUN}/contributions/C02_D2_on_D0_before_after.svg), [D1 paired](../{RUN}/contributions/C02_D2_on_D1_paired.csv), [D1 Before–After](../{RUN}/contributions/C02_D2_on_D1_before_after.svg), [review annotations](../{RUN}/review/review_annotations.csv).

**Conclusion:** Giữ làm ứng viên cho BT1/BT2; middle-third baseline vẫn bắt buộc. Chưa promote hoặc khẳng định tăng accuracy từ chính proxy mà D2 tối ưu.

## C03 — GMM-HMM: ổn định số và thiếu support

**Problem:** Phase 00 đã gặp NaN với word mix2. Dữ liệu ít nhưng có nhiều states/mixtures có thể làm component gần như không nhận posterior mass.

**Root cause:** Khởi tạo/capacity và posterior support có liên quan tới collapse; nguyên nhân riêng phải đọc health. Chưa có matched ablation để định lượng đóng góp riêng của temporal init, priors hay floor.

**Proposed solution:** Temporal state bins → KMeans; init probabilities rõ ràng; diagonal covariance và floor sau mỗi M-step; priors; actual occupancy logging; một retry cùng D/S/M với regularization mạnh hơn. Scaler chung các lớp của fold train. Config thiếu model lớp bị đánh FAIL, không bỏ nhãn/mẫu.

**Before–After comparison:** Failure Phase 00 chỉ là nguồn chẩn đoán, không phải matched control với Phase 01. Phase 01: lightweight vowel 5/5 và word 52/52 model hợp lệ; stress vowel 5/5 nhưng tất cả chạm cap và có support warning; stress word chỉ 47/52 hợp lệ dù đã retry năm lớp.

{failtable}

**Ablation study:** Unregularized/default-init matched controls NOT_RUN ở Phase 01. Light/heavy configs đổi D/S/M nên không dùng chênh accuracy để suy tác dụng riêng của một thành phần. Support guard làm failure minh bạch, không tự tạo gain recognition.

**Trade-off:** Tính occupancy mỗi E-step và clamp làm thuật toán regularized/floored, không còn pure ML EM. Chỉ ghi data LL, không bịa MAP objective. Stress word EM fit {pilot[3]['fit_only_total_seconds']:.3f}s so với lightweight {pilot[2]['fit_only_total_seconds']:.3f}s; capacity khác nên đây là stress cost, không là efficiency ablation.

**Artifact:** [pilot summary](../{RUN}/pilot_summary.json), [mọi model health/history](../{RUN}/pilot_model_health.json), per-config convergence/confusion/bundle và prediction CSV có technical FAIL khi thiếu class set.

**Conclusion:** Giữ adapter/diagnostics và baseline hợp lệ. Không promote stress word 7×3; floor chống NaN không sửa được thiếu posterior support. Phase04/05 phải giữ ô/lớp FAIL và giới hạn retry; chưa claim causal gain cho temporal init/priors/floor.

## Quy tắc duy trì

Các phase sau giữ bảy trường trên, IDs/hash, paired validation tables, PNG/SVG, negative outcomes và lịch sử quyết định. Human GT khác heuristic; CV selection khác official evaluation. Trình bày Problem → Solution → Before/After → Discussion, tập trung kết quả thay vì lý thuyết hoặc liệt kê công việc code.
'''
 # Light editorial spacing for recurring technical phrases, without altering paths/IDs.
 for old,new in [('Phase01','Phase 01'),('Phase02','Phase 02'),('Phase03','Phase 03'),('Phase04','Phase 04'),('Phase05','Phase 05'),('fold0','fold 0'),('giữD0','giữ D0'),('giữD1','giữ D1'),('giữD2','giữ D2'),('D0+middle','D0 + middle'),('D0+D2','D0 + D2'),('D1+middle','D1 + middle'),('D1+D2','D1 + D2')]:tracker=tracker.replace(old,new)
 (ROOT/'reports/CONTRIBUTION_TRACKER.md').write_text(tracker)
 status=dict(phase='01',status='PASS',completion_scope='shared DSP, full train coverage, review, paired proxy/limited validation, bounded HMM pilot; expected stress config failure retained',dataset_version=data['datasets'],split_status={'vowels':'provisional140train_user_authorized; official split confirmation pending','words':'1040train20speakers52labels','grouped_folds':'preflight_mapping_reused_unchanged'},official_test_status={'vowels':'NOT_RUN_SEALED_NO_AUDIO_READ','words':'NOT_AVAILABLE_NOT_SEARCHED'},completed=['modules/config/CLI','1180 train coverage and byte integrity','D0/D1 and vowel-only D2','MFCC13/26/39, FFT, delta full crop context','2360 deterministic cache entries','grouped fold/metrics/prediction/failure framework','56 train review records; no fake ground truth','4 one-fold HMM baseline pilot configs + 2 D1 lightweight paired ablations','component ablation on fixed review subset','MasterPlan section15 and contribution tracker','Phase00 immutability check'],failed=[{'scope':r['config_id'],'status':'FAIL','valid_models':r['valid_models'],'expected_models':r['classes'],'failed_labels':[h['label_id'] for h in failure],'reason':'component posterior occupancy <1 after one retry; whole config marked incomplete','official_test':False} for r in pilot if r['status']!='PASS'],blocked=[{'id':'B01','scope':'official vowel test/final protocol only','reason':'teacher split confirmation pending; does not block train development'},{'id':'B03','scope':'GT boundary error and audio label verification','status':'manual_review_pending','reason':'No human annotation; proxy only'},{'id':'B04','scope':'release/submission','reason':'Teams instructions and GitHub publish permission pending; development continues'}],selected_configs={'DSP':'configs/dsp_baseline.json','candidates':'configs/dsp_candidates.json','mandatory_detector':'D0','D1_vowels':'NOT_SELECTED_negative_fold0','D1_words':'CANDIDATE_positive_fold0_not_fivefold_winner','D2':'CANDIDATE_no_downstream_accuracy','FFT':'full magnitude N512/1024/2048 fixed480samples','MFCC':'HTK26 ln DCTIIortho c0 width9nearest; D13/26/39; no utteranceCMVN','HMM':'stable adapter policy; no final model/grid winner'},artifacts={'report':'reports/phase01/PHASE_01_REPORT.md','run':str(RUN),'tracker':'reports/CONTRIBUTION_TRACKER.md','review':str(RUN/'review/index.html'),'annotations':str(RUN/'review/review_annotations.csv'),'acceptance':'reports/phase01/phase01_acceptance.json','tests':'reports/phase01/phase01_tests.log','decisions':'reports/phase01/decisions.md'},next_actions=['Human-review 56 selected train clips; prioritize lost vowel examples and clipping word.','Keep D0 baseline; run required BT1/2 grouped CV in their own phases before promoting D1/D2.','Use same fold0 D1 word evidence as pilot only; retain positive/negative cases and complete fivefold later.','Address actual low component occupancy policy before full GMMHMM grids; retain explicit failed configs with sameS/M.','User confirms official vowel split with teacher; official test remains sealed.','Maintain contribution IDs/evidence/negative results and common-scale figures in all later phases.','Do not retrain PASS checkpoints merely to change plots/report.'])
 status['artifacts'].update({'report':'reports/phase01/PHASE_01_REPORT.md','acceptance':'reports/phase01/phase01_acceptance.json','tests':'reports/phase01/phase01_tests.log','source_inputs':'reports/phase01/phase01_source_inputs.json'})
 write_json(REPORTS/'phase01_status.json',status)
 print('Built Phase01 report/status/tracker from executed artifacts')
if __name__=='__main__':main()
