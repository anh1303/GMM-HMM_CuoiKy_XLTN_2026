"""Editorial rendering only. Does not train, predict or change historical artifacts."""
from pathlib import Path
import json,re
R=Path('reports/bt1_bt2');E=Path('experiments/bt1_bt2/advanced_v1')
def load(name):return json.loads((E/name).read_text())
def table(file):return '\n'.join(line for line in (R/file).read_text().splitlines() if line.startswith('|'))
clean_table=table('ADVANCED_RESEARCH_REPORT.md');robust_table=table('ROBUSTNESS_REPORT.md');compare_table=table('FINAL_CANDIDATE_COMPARISON.md');analysis_old=(R/'ACOUSTIC_ERROR_ANALYSIS.md').read_text();example_lines='\n'.join(line for line in analysis_old.splitlines() if line.startswith('- '));boot=load('speaker_bootstrap.json');pairs=load('paired_summary.json')
protocol='''Tất cả kết quả là **provisional grouped cross-validation** trên 140 mẫu train, 28 speaker và 5 folds đã khóa (30/30/30/25/25 mẫu validation). Official test vẫn sealed; không đọc audio test. Cấu hình được chọn trên chính CV này nên kết quả không phải đánh giá độc lập sau model selection.

Giữ nguyên dữ liệu, Shared Core và kết quả Phase 00–03. Không sửa hoặc chạy HMM. Các checkpoint sạch và clean predictions đã PASS được tái sử dụng; chỉ fit những cấu hình mới có trong ma trận thí nghiệm.
'''
links='''[Toàn bộ summaries](../../experiments/bt1_bt2/advanced_v1/all_clean_summaries.json) · [Paired results](../../experiments/bt1_bt2/advanced_v1/paired_summary.json) · [Robustness CSV](../../experiments/bt1_bt2/advanced_v1/robustness_summary.csv) · [Figures PNG/SVG](../../experiments/bt1_bt2/advanced_v1/figures/)'''
adv='''# Advanced research — BT1–BT2

'''+protocol+'''
## C10: cepstral spectral smoothing

Đã đọc các nguồn local sau, không coi đây là việc đọc toàn bộ tài liệu:

- Rabiner–Schafer, *Introduction to Digital Speech Processing*: PDF 54–58 (§5.1–5.3.1) và 62–64 (§5.4): định nghĩa cepstrum, tính gần đúng bằng DFT, liftering và làm trơn phổ. N=512 vẫn có sai số aliasing trong miền quefrency.
- CMU, Kishore Prahallad, *Spectrogram, Cepstrum and Mel-Frequency Analysis*: slide 17–22, đặc biệt 20–21 về log spectral envelope/details.
- Phạm Đức Thiện (2021): PDF 38–41, trang in 26–29, §2.2.1–2.2.2. PDF 54/trang in 42 được dùng để tham khảo vùng formant, không phải nhãn chuẩn của dataset này.

Mỗi frame 30 ms/Hamming được FFT 512 điểm. Tính `IFFT(log(max(magnitude, 1e-12)))`, giữ phần thực, rồi nhân lifter đối xứng giữ các chỉ số `0..Q` và `-Q..-1`. Cutoff 0,5/1/2 ms tương ứng Q=8/16/32 ở 16 kHz. Reconstructed magnitude envelope là `exp(real(FFT(lifter*cepstrum)))`. Giữ đủ 512 chiều và cùng phép biến đổi trước frame averaging cho train/query. Có kiểm tra symmetry, indexing, finite, overflow và kích thước. Không dùng complex cepstrum hoặc tái tạo waveform; không thử classifier log-envelope riêng.

Kết quả 82/86/89 trên 140 mẫu, so raw FFT 90 và FFT-L2 113. Vì cả ba cutoff không vượt raw control và robustness không vượt L2, nhánh này dừng. Contrast normalization có điều kiện **NOT_RUN**; không thử thêm cutoff để săn điểm.

## C2: prototype capacity và C12: soft matching

Giữ D2, MFCC13, scaler train-only, frame-wise score và seed42/n_init10/max_iter300. K2/3/4/5 đạt 124/125/126/125 mẫu đúng; K3 được reuse. K4 chỉ tăng một mẫu nhưng fold SD giảm từ 7,92 xuống 5,91 pp, vì vậy được dùng như một nominee cho screening scoring, không được tuyên bố là optimum chắc chắn. Mô hình K4 lớn hơn K3 33,3% về số centroid. K3 vẫn là control đơn giản hơn.

Với đúng centroid K4 đã fit, score mỗi frame là `-tau * (logsumexp(-d²/tau) - log(K))`, sau đó lấy mean frame. Class có cùng K nên thành phần `tau*log(K)` không tạo thiên lệch giữa lớp. Tau 0,1/1/10 lần lượt đạt 126/126/130. Không retrain centroid khi đổi scoring. Một capacity ablation bổ sung K3 với tau10 đạt 126, cho thấy kết quả phụ thuộc tương tác capacity/scoring; không mở toàn grid K×tau.

Final candidate sạch K4/tau10 đạt **130/140 = 92,86%**, so incumbent 125/140 = 89,29%. Leave-one-out: bỏ soft → 126 (exact K4 hard control), bỏ D2 → 124, bỏ scaler → 116, giảm về K3 → 126. Khi bỏ scaler vẫn giữ tau10 để đo tác động vận hành; đơn vị khoảng cách đổi nên đây không phải cô lập nhân quả hoàn toàn của normalization.

## C13: discriminative weighting

Estimator được cố định trước khi chạy: lấy mean của từng utterance sau scaler; lấy mean utterance trong từng speaker/class, rồi các speaker có trọng số bằng nhau. Class cũng có trọng số bằng nhau. `B=mean_c((mu_c-grand_mean)²)`, `W=mean_c(mean_s((mu_sc-mu_c)²))`; dùng `clip(B/(W+1e-6),0.1,10)` rồi chia cho mean weight để 13 trọng số có mean1. Mọi thống kê chỉ dùng fold train.

Scoring-only giữ nguyên K4 centroid/scaler/D2 và thay squared Euclidean bằng weighted squared Euclidean. Kết quả **122 so 126** của matched control. Gate cho weighted feature-space refit yêu cầu thêm ít nhất hai mẫu đúng; không đạt nên bước đó **NOT_RUN**. Trọng số lớn không chứng minh coefficient có vai trò nhân quả trong phát âm.

## Conditional experiments

C14 được mở vì MFCC incumbent mất 35 mẫu đúng ở SNR10. Thử đúng hai single-factor controls trên K4/D2/framewise hard: RobustScaler train-only (median/IQR) đạt127, và suppress c0 sau StandardScaler đạt126. C0 vẫn được giữ trong vector13 chiều nhưng contribution của nó bị đặt0. Không utterance-centering; không ghép robust scaling với soft/Fisher trong lượt này.

C11 frequency bands được **DEFERRED**: điều kiện FFT-L2 giảm hơn10 pp tại SNR10 không xảy ra. Không có kết quả band analysis để diễn giải. Không có Cartesian product; các control bỏ thành phần không được tính là proposed combination mới.

## Toàn bộ kết quả sạch

'''+clean_table+'''

Bảng lưu cả negative results và leave-one-out. Timing fit/score được đo trong các lượt chạy khác nhau, không phải repeated benchmark. Với các run mới, cột bytes trong bảng này chỉ tính centers; bảng buffer đầy đủ trong verification tách scaler/weights khỏi pickle metadata.

## Paired speaker bootstrap

'''
for p in boot:adv+=f"- {p['before']} → {p['after']}: {p['delta_pp']:+.2f} pp, interval95% [{p['lower_95']:.2f}, {p['upper_95']:.2f}] pp.\n"
adv+='''
Dùng 10.000 paired speaker-block resamples, seed42; mỗi speaker có5 utterances. Các interval đều chứa0 và không loại selection bias hoặc sự phụ thuộc giữa các fold models. Không gọi đây là bằng chứng independent significance.

## Paired gains/losses so incumbent cùng họ

'''
for p in pairs:adv+=f"- {p['method']} so {p['baseline']}: {p['delta_pp']:+.2f} pp, gained {p['gained']}, lost {p['lost']}.\n"
adv+='\n![Clean comparisons](../../experiments/bt1_bt2/advanced_v1/figures/mfcc_clean_comparison.png)\n\n'+links+'\n'
(R/'ADVANCED_RESEARCH_REPORT.md').write_text(adv)
robust='''# Robustness evaluation

'''+protocol+'''
## Protocol

Frozen clean-trained fold checkpoints; không training augmentation. Noise là Gaussian trắng với seed lấy từ tám byte đầu SHA256 của `42:file_id:condition`. Mỗi SNR có realization riêng cố định, dùng chung cho mọi phương pháp. Tính công suất từ clean D0 speech span, rồi rescale noise theo công suất noise đo trên chính vùng đó để đạt20/10/0 dB. Không dùng toàn file có khoảng lặng làm reference power.

Gain0,5/2 nhân toàn waveform float64. Không hard clip; metadata ghi số mẫu vượt±1, peak và achieved SNR. Corrupted arrays được lưu cùng hash để các phương pháp và lượt sau dùng đúng input. Detector và D2 chạy lại trên corrupted audio. Clean crop chỉ được dùng trong diagnostic toán học riêng, không dùng làm oracle cho benchmark chính.

'''+robust_table+'''

Số trong bảng là **correct/140**, không phải phần trăm. Accuracy, macro-F1, per-class recall, fold mean/sample SD, failure và paired gained/lost của từng condition nằm trong metrics/CSV.

## Kết quả và trade-off

FFT-L2 đạt113/140 dưới cả hai gain; fixed-crop diagnostic kiểm tra280 trường hợp cho sai số feature gần precision máy. Điều này phù hợp với tính bất biến L2 theo positive gain khi crop/grid cố định. Trong end-to-end pipeline, floor của energy hoặc sự thay đổi crop vẫn có thể làm mất tính chất đó.

Noise làm FFT tăng accuracy trong realization này: FFT-L2 đạt119/120/115 ở20/10/0dB so113 sạch. Không diễn giải thành noise là denoising hay một cải tiến được chứng minh. Detector được chạy lại nên vùng lấy feature cũng thay đổi; spectral perturbation và margin có thể đóng góp. Cần nhiều realization hoặc điều kiện khác để kiểm tra khả năng lặp lại.

MFCC incumbent giảm125→118/90/75 ở20/10/0dB. Soft K4/tau10 tuy sạch130 nhưng đạt112/89/73 dưới noise, kém incumbent ở ba điều kiện này. RobustScaler K4 hard đạt127 sạch và120/92/78 dưới noise: một trade-off đáng giữ để báo cáo, chưa phải thắng mọi phương pháp. Không ghép soft và robust nếu chưa có matched evidence.

Fallback không bị loại khỏi mẫu số; mỗi condition giữ đủ140 dự đoán. Các lỗi kỹ thuật được shared evaluation tính trong denominator. Runtime benchmark gồm cache/corruption I/O, frontend và scoring; cache warming khác nhau nên không dùng để xếp hạng CPU công bằng. Chưa chạy repeated noise, speech noise, speed perturbation hoặc clipping stress.

![Accuracy and degradation](../../experiments/bt1_bt2/advanced_v1/figures/robustness_curves.png)

[Common-scale confusion SNR10](../../experiments/bt1_bt2/advanced_v1/figures/confusions_snr10.png) · [Corruption metadata](../../experiments/bt1_bt2/advanced_v1/corruptions/) · [Full summary](../../experiments/bt1_bt2/advanced_v1/robustness_summary.csv)
'''
(R/'ROBUSTNESS_REPORT.md').write_text(robust)
acoustic=load('analysis/acoustic_all.json');accepted=sum(a['f0_median_hz'] is not None for a in acoustic)
analysis='''# Acoustic error analysis

'''+protocol+'''
## Chọn ví dụ và giới hạn acoustic estimates

Chọn fileID nhỏ nhất trong mỗi gained/lost contrast: rawFFT→L2, MFCC meanK3→framewiseK3, incumbent→candidate. Thêm hai lỗi còn lại đầu tiên theo fileID cho các model chính. Cả danh sách chọn và dữ liệu acoustic của đủ140 utterances được lưu; không chỉ chọn các hình thuận lợi.

F0 là estimate ACF trên frame80ms/Hamming, hop20ms, tìm peak trong khoảng60–400Hz và chỉ giữ peak normalized ACF≥0,5. Có thể có octave/subharmonic errors và zero-padding ở đoạn ngắn. Không có F0 ground truth, không suy F0 thành giới tính hoặc danh tính speaker.

Spectral envelope1ms dùng cố định cho minh họa, độc lập với lựa chọn classifier. Peak candidates chỉ là đỉnh prominence≥2dB, cách nhau≥6bins, trong200–4000Hz; FFT512 có bin spacing31,25Hz. Không tự gọi các đỉnh đó là F1/F2/F3 thật và không báo formant error khi không có nhãn đáng tin cậy.

'''+f'Có estimate F0 đạt điều kiện ở **{accepted}/140** utterances. '+'Biến thiên F0, RMS, MFCC và train-only within/between distances chỉ gợi giả thuyết; không chứng minh nguyên nhân gây nhầm lớp. Các khoảng cách raw/envelope khác thang đo; ratio chỉ có ý nghĩa mô tả hạn chế. Không dùng chúng thay OOF recognition.\n\n## Lỗi và ví dụ đã lưu\n\n'+example_lines+'''

Margin thô giữa mean-Euclidean và framewise squared distance có đơn vị khác nhau, không so trực tiếp độ lớn giữa hai score definitions.

## Finding: K1 framewise không đổi quyết định

Với cùng transform và một centroid μc cho mỗi lớp:

`mean_t ||x_t − μc||² = ||mean_t x_t − μc||² + mean_t ||x_t − mean_t x_t||²`.

Hạng thứ hai không phụ thuộc lớp. Bình phương khoảng cách Euclidean cũng không đổi argmin. Vì vậy query mean và framewise K1 có cùng quyết định, kể cả tie-breaking nếu giữ label order. Unit test xác nhận identity; lịch sử cả hai đạt80/140, đây không phải cải tiến.

Khi K>1, mỗi frame có thể chọn prototype khác nhau. `mean_t min_k d²(x_t, μck)` không còn bằng khoảng cách từ mean tới một centroid cộng một hạng variance chung. Cách matching này giữ một phần thông tin phân bố frame nhưng không giữ thứ tự thời gian.

![MFCC and F0 descriptive distributions](../../experiments/bt1_bt2/advanced_v1/figures/acoustic_distributions.png)

[All acoustic values](../../experiments/bt1_bt2/advanced_v1/analysis/acoustic_all.json) · [Fixed examples](../../experiments/bt1_bt2/advanced_v1/analysis/selected_examples.json) · [Multi-speaker same-vowel spectra](../../experiments/bt1_bt2/advanced_v1/figures/speakers_a.png)
'''
(R/'ACOUSTIC_ERROR_ANALYSIS.md').write_text(analysis)
final='''# Final candidate comparison

'''+protocol+'\n'+compare_table+'''

Hai bảng đầu là clean metrics và correct/140 qua sáu conditions; bảng cuối phân loại contribution.

## Quyết định

- **BT1:** giữ FFT-L2, historical ID `fft_combined`; không đổi ID hoặc model cũ. Smoothing không cải thiện trong ngân sách đã thử.
- **BT2, ưu tiên clean/gain:** candidate D2 + StandardScaler + framewise soft matching, K4/tau10 đạt130/140=92,86%. Mức tăng so incumbent là3,57pp, với paired speaker interval còn chứa0.
- **BT2, white-noise trade-off:** RobustScaler K4 hard đạt127 sạch,120/92/78 ở20/10/0dB, tốt hơn soft candidate dưới noise. Giữ CONDITIONAL để báo cáo. Chưa có một winner toàn bộ điều kiện; không tự ghép soft+robust.

C10 REJECT cho các cutoff đã thử; C11 DEFERRED; C12 CONDITIONAL vì clean gain nhưng noise giảm; C13 scoring REJECT và weighted refit DEFERRED; C14 CONDITIONAL. Không gọi việc dùng thư viện hoặc preprocessing là scientific novelty.

## Models và runner

FFT-L2 dùng `experiments/phase02_03/v1/refit/fft_combined.pkl` giữ nguyên. Candidate BT2 được fit một lần trên toàn140 train tại `models/bt2/advanced_v1/mfcc_soft_tau10.0.pkl`; đây là provisional refit, không dùng để tính OOF. Fold checkpoints ở run mới; không thay bundle lịch sử.

```sh
PYTHONPATH=src preflight/.venv/bin/python scripts/advanced_predict.py \\
  --model <trusted-model.pkl> --manifest <validation.csv> --output <new-folder>
```

Runner hỗ trợ advanced frontend/scoring; split ngoài train/validation bị chặn mặc định. Cờ `--allow-official-test` chỉ dùng sau khi người dùng xác nhận split. Verification dùng validation audio và kiểm tra guard trước khi đọc audio; không chạy official test. Task CLI cũ vẫn phục vụ baseline, còn advanced model dùng runner này.

## Artifact và giới hạn

Timing phân biệt fit, score và end-to-end robustness I/O; không là repeated benchmark. Cột centers bytes của run mới không gồm scaler/weights; verification lưu buffer bytes đầy đủ và pickle bytes riêng. PCA hoặc feature weights không được dùng như bằng chứng nhân quả.

Tiếp theo có thể lặp noise realizations hoặc lấy thêm speaker dữ liệu độc lập; không mở rộng search ở lượt này. Chưa có official accuracy, clean-machine installation validation hoặc formant ground truth.

![Confusion comparison](../../experiments/bt1_bt2/advanced_v1/figures/confusions_clean.png)

'''+links+'\n'
(R/'FINAL_CANDIDATE_COMPARISON.md').write_text(final)
print('Polished four Vietnamese reports; no experiments repeated')
