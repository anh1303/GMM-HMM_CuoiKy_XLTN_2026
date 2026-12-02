"""Build two readable notebooks around the approved shared production runtime."""
from pathlib import Path
import json,uuid,textwrap
from notebook_presentation import polish

def md(s):return dict(cell_type='markdown',id=uuid.uuid4().hex[:8],metadata={},source=textwrap.dedent(s).strip()+'\n')
def code(s):return dict(cell_type='code',id=uuid.uuid4().hex[:8],metadata={},source=textwrap.dedent(s).strip()+'\n',execution_count=None,outputs=[])
def section(i,title,tag='TỪ PHƯƠNG PHÁP ĐẾN KẾT QUẢ'):
    return md(f'<a id="section-{i}"></a>\n\n## {i}. {title}\n\n<span style="color:#0f766e;font-size:14px;font-weight:700;">{tag}</span>')

def setup(task):
    parameter='N_FFT = 512' if task=='bt1' else 'K = 4'
    key='baseline_fft_nfft=N_FFT' if task=='bt1' else 'baseline_mfcc_k=K'
    return code(f'''
# CẤU HÌNH: NFFT/K chỉ chọn baseline; final giữ specification đã duyệt.
AUDIO_PATH = None           # None chọn gained example thật; WAV ngoài manifest dùng all-train model
{parameter}
GAIN = 1.0                  # 1.0 và False là override hợp lệ, không bị coi là thiếu
ADD_NOISE = False
SNR_DB = 10.0
NOISE_SEED = 42
TRUE_LABEL = None           # không đoán nhãn WAV ngoài dataset từ tên file
RESULT_SET = "official"     # official / development; không chạy lại evaluation mặc định
PLAY_AUDIO = True
SHOW_INTERMEDIATE = True
SHOW_ALL_FILES = True
SAVE_FIGURES = True
FIGURE_DIR = "outputs/notebooks"

from pathlib import Path
import sys,os,numpy as np,pandas as pd,matplotlib.pyplot as plt
ROOT = next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'pyproject.toml').exists())
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src'))
from xltn.presentation.runtime import *
from xltn.presentation.notebook_tools import *
from xltn.presentation import plots
from xltn.dsp import frames
from scipy.fft import dct
%matplotlib inline
plt.rcParams.update({{'font.size':11,'figure.dpi':110}})
CFG=load_config('{task}',dict(audio_path=AUDIO_PATH,{key},gain=GAIN,add_noise=ADD_NOISE,
    snr_db=SNR_DB,noise_seed=NOISE_SEED,true_label=TRUE_LABEL,result_set=RESULT_SET,
    play_audio=PLAY_AUDIO,show_intermediate=SHOW_INTERMEDIATE,show_all_files=SHOW_ALL_FILES,
    save_figures=SAVE_FIGURES,output_dir=FIGURE_DIR))
INP,RESULTS=infer(CFG)
BASE,FINAL=RESULTS
display(result_table(RESULTS))
print('File inference:',INP['path'],'| SR:',INP['sr'],'| N samples:',len(INP['audio']))
print('Các bảng tổng hợp đọc saved results:',RESULT_SET,'; không tự retrain hoặc chạy lại toàn tập.')
audio(INP['clean'],CFG,INP['sr'])
''')

def common():
    return [section(1,'Tìm đoạn phát âm bằng Weighted Histogram','PHƯƠNG PHÁP CƠ SỞ TỪ TÀI LIỆU'),md(r'''
Một nguyên âm thường nằm giữa các khoảng nền. Ta chia frame 30 ms, hop 10 ms, loại DC toàn file và tính năng lượng có cửa sổ Hamming:

\[E_i=\frac1L\sum_n(x_i[n]w[n])^2,\qquad e_i=10\log_{10}(\max(E_i,10^{-12})).\]

Histogram 48 bins được làm mượt Gaussian. Lấy **hai local maxima đầu tiên theo vị trí** (không phải hai đỉnh cao nhất), rồi tính
\[T=\frac{WM_1+M_2}{W+1},\quad W=1,\qquad s_i=[e_i>T].\]

Đây là energy-only adaptation của Giannakopoulos theo hướng Histogram trên Chapter 6, dùng log-energy cho nguyên âm cô lập; không phải đóng góp thuật toán mới của nhóm. Hai đỉnh không bảo đảm tương ứng hoàn hảo với speech/silence. Khi không có hai đỉnh phù hợp, Otsu là engineering fallback; nếu không có island đủ dài thì giữ full audio và ghi flag. Minimum region và padding theo immutable spec, không nhầm minimum silence 300 ms của lecture thành minimum speech.

All-train specification dùng σ=3; checkpoint held-out dùng đúng fold-local calibration policy (có fold dùng σ=2). Visual reference labels do agent tạo đã được phép dùng để hiệu chỉnh, không phải annotation độc lập bằng nghe. Không dùng test để hiệu chỉnh.
'''),code('''
emit(plots.spectrogram(INP,FINAL,CFG),CFG,'01_wave_spectrogram')
emit(plots.segmentation(INP,FINAL,CFG),CFG,'02_weighted_histogram')
S=FINAL['segment']; M=FINAL['measure']; REGION=FINAL['region']
hh=M['energy_histogram']; pp=hh['peaks'][:2]
display(pd.DataFrame({'peak':['M'+str(i+1) for i in range(len(pp))],
    'log_STE_db':hh['centers'][pp],'smoothed_count':hh['smooth'][pp]}))
if len(pp)==2 and not hh['fallback']:
    W=FINAL['meta']['detector_spec']['weight']
    T=(W*hh['centers'][pp[0]]+hh['centers'][pp[1]])/(W+1)
    np.testing.assert_allclose(T,S.high_db)
display(pd.DataFrame([dict(speech_start_s=S.start/INP['sr'],speech_end_s=S.end/INP['sr'],
    nominal_middle_start_s=REGION['nominal_middle_start']/INP['sr'],
    nominal_middle_end_s=REGION['nominal_middle_end']/INP['sr'],
    selected_frames=REGION['n_frames'],threshold_db=S.high_db,fallback=S.fallback,
    sigma=FINAL['meta']['detector_spec']['smoothing_sigma'],scope=FINAL['meta']['scope'])]))
audio(INP['audio'][S.start:S.end],CFG,INP['sr'])
'''),md('''**Nhận xét.** Mask được tính trước padding; vùng crop trên hình đã qua lọc island, mở rộng và merge. Không nối cắt các khoảng nội bộ của waveform. Energy-only giữ phương pháp dễ giải thích; Spectral Centroid không nằm trong specification đã duyệt. Hình và threshold đều lấy từ đúng model scope tạo prediction của query.'''),section(2,'Lấy 1/3 giữa và chia khung'),md(r'''
Chia speech span thành ba phần có độ dài bằng nhau, lấy phần giữa. Recognition framing neo ở đầu speech crop; ưu tiên các frame nằm trọn trong vùng giữa. Nếu quá ngắn, nearest-frame fallback phải được ghi rõ.

Frame 30 ms tương ứng 480 mẫu ở 16 kHz; hop 10 ms tương ứng 160 mẫu. Đây là lựa chọn triển khai phù hợp bài toán, không phải một bộ tham số duy nhất bắt buộc của đề.
'''),code('''
emit(plots.framing(INP,FINAL,CFG),CFG,'03_frame_hamming')
FR,FRAME_INDEX,WINDOW=plots.frame_arrays(INP,FINAL,CFG)
STABLE=REGION['indices']
print('Full crop frame grid:',FR.shape,'; selected:',len(STABLE),'; frame minh họa:',FRAME_INDEX)
assert FRAME_INDEX in STABLE
''')]

def final_sections(task,start):
    return [section(start,'Kết quả chính theo đề — Official Test','KẾT QUẢ ĐỌC TỪ SAVED PREDICTIONS'),md('''
Bảng chính mặc định là official test đã được người dùng cho phép đánh giá. Accuracy, confusion matrix, per-file Đúng/Sai và gained/lost dùng cùng tập và cùng mẫu số. Nếu chuyển `RESULT_SET="development"`, các bảng sẽ chuyển sang grouped OOF với fold-local calibration; đó là bằng chứng lựa chọn phương pháp, không phải test.

Baseline tốt nhất được chọn **chỉ để xuất confusion matrix theo đề**: accuracy cao nhất rồi NFFT/K nhỏ nhất khi đồng hạng; BT2 chọn trong K2–5. Việc này không thay đổi final method. Tất cả ô đúng/sai đồng hạng được highlight. Bảng tổng hợp không phải inference vừa thực hiện trên toàn tập mỗi lần Run All.
'''),code('''
display(parameters(CFG))
emit(plots.parameter_grid(CFG['task'],CFG),CFG,'parameter_grid')
main_evaluation(CFG)
'''),section(start+1,'Bằng chứng development và robustness','PHÂN BIỆT GIAO THỨC'),md('''
Các đối chứng dưới đây là Histogram cùng specification cố định σ3 trên development; không trộn với fold-local OOF hoặc official test. Chỉ gọi một thay đổi là cải tiến độc lập khi có đối chứng cùng protocol. Không quy composite gain cho riêng một thành phần.

Robustness là saved **development fold-local** trên năm noise realizations, model fit clean train. Nominal SNR giữ power reference của benchmark đã khóa; không coi là SNR chính xác trên vùng speech thật. Gain inference ở query và bảng robustness này có scope riêng, được ghi rõ.
'''),code('''
display(controls(CFG))
display(stats([best_baseline(CFG['task'],dict(CFG,result_set='development')),
               registry(CFG)['final'][CFG['task']]],dict(CFG,result_set='development')))
display(robustness(CFG))
'''),section(start+2,'Xem từng quyết định: gained, lost và failure'),md('''
Chọn ca thật từ các predictions đã align file ID và nhãn. Mỗi ca được inference lại bằng đúng checkpoint tương ứng; giữ cả lost và failure. Nếu một loại không xuất hiện, ghi rõ thay vì dựng ví dụ thuận lợi. Nhãn WAV ngoài manifest chỉ được dùng nếu người dùng cung cấp, không suy từ tên file.
'''),code('''
display(case_table(CFG))
CASES=examples(best_baseline(CFG['task'],CFG),registry(CFG)['final'][CFG['task']],CFG)
for kind in ['gained','lost','failure']:
    if CASES[kind] is None:
        display(Markdown('**'+kind+':** không có trường hợp phù hợp trên tập này.'))
    else:
        display(Markdown('### '+kind+' · '+CASES[kind]))
        CASE_INPUT,CASE_RESULTS=show_case(CASES[kind],CFG,'case_'+kind)
'''),section(start+3,'Chạy WAV tùy chỉnh và bàn giao'),md(f'''
Đổi `AUDIO_PATH` ở cell đầu rồi Run All, hoặc chạy `python run_{task}.py`. Hai nơi gọi cùng `xltn.presentation.runtime.infer`. WAV thuộc train dùng held-out speaker fold; WAV test và WAV ngoài manifest dùng compatible all-train models. `TRUE_LABEL=None` với WAV ngoài manifest có nghĩa là chưa biết nhãn: chỉ báo prediction/scores, không báo accuracy.

`GAIN=1.0` và `ADD_NOISE=False` là override tường minh. Khi đổi gain/noise, segmentation và feature extraction thực sự chạy lại; saved clean predictions chỉ phục vụ bảng tổng hợp. Tham số baseline NFFT/K không âm thầm đổi final FFT512 hoặc final MFCC K2. Muốn đổi mathematical contract cần checkpoint tương thích và quyền fit riêng; notebook không tự train.

PNG/SVG xuất vào `outputs/notebooks/`, tách khỏi immutable evidence. Nguồn và checklist: [Finalization report](../reports/bt1_bt2/FINALIZATION_REPORT.md), [Evidence index](../reports/bt1_bt2/REPORT_EVIDENCE_INDEX.md).
''')]

def build(task):
    fft=task=='bt1';title='phổ FFT và chuẩn hóa utterance/class' if fft else 'MFCC, scaling, c0 và Hard Matching'
    toc=['Tìm đoạn phát âm','Middle-third và framing','Biểu diễn phổ','Baseline theo đề','Cải tiến có đối chứng','Kết quả official test','Development và robustness','Gained/lost/failure','WAV tùy chỉnh'] if fft else ['Tìm đoạn phát âm','Middle-third và framing','MFCC từng bước','Baseline K1 và K-means','StandardScaler','Suppress c0','Hard Matching','Kết quả official test','Development và robustness','Gained/lost/failure','WAV tùy chỉnh']
    cells=[md(f'# {task.upper()} · Nhận dạng nguyên âm bằng {title}\n\nVấn đề → Nguyên lý → Thực hiện → Hình minh họa → Kết quả → Nhận xét. Notebook dùng model đã fit và saved evidence, không tự train hoặc chọn lại phương pháp theo test.\n\n**Hai scope riêng:** Official Test là kết quả báo cáo cuối theo đề; Development Cross-Validation là bằng chứng nghiên cứu/lựa chọn. Số lượng thực tế lấy từ manifest, không cố chia lại để khớp số mẫu mô tả trong đề.\n\n### Mục lục\n'+ '\n'.join(f'{i}. [{t}](#section-{i})' for i,t in enumerate(toc,1))),setup(task),*common()]
    if fft:
        cells += [section(3,'FFT magnitude và zero-padding'),md(r'''
Với mỗi frame đã nhân Hamming, lấy vector **full magnitude FFT** có N chiều. Hình có thể chỉ vẽ nửa phổ dương do tính đối xứng, nhưng classifier không giảm số chiều. Tăng NFFT từ512 lên1024/2048 làm lưới tần số dày hơn; quan sát vẫn dài30 ms nên không mặc nhiên tăng độ phân giải vật lý.
'''),code('''
emit(plots.fft_sampling(INP,BASE,CFG),CFG,'04_fft_sampling')
N=BASE['model']['config']['nfft']
RAW,STARTS=frontend.fft_features(INP['audio'][BASE['segment'].start:BASE['segment'].end],dsp(CFG),N)
SELECTED=RAW[BASE['region']['indices']]
np.testing.assert_allclose(SELECTED,BASE['features'],atol=1e-12)
print('Stable FFT vectors:',SELECTED.shape,'; full N dimensions:',N)
'''),section(4,'Baseline: utterance → speaker → class → Euclidean'),md(r'''
Baseline chỉ dùng Histogram và middle-third; không có log/L2 của spectrum . Với M stable frames:
\[q_u=\frac1M\sum_m |FFT(x_mw)|,\quad q_s=\operatorname{mean}_{u\in s}q_u,\quad \mu_c=\operatorname{mean}_{s\in c}q_s.\]
Người nói có trọng số bằng nhau. Query cũng là vector trung bình; dự đoán bằng \(\arg\min_c\|q-\mu_c\|_2\).
'''),code('''
Q=BASE['features'].mean(0); MU=BASE['model']['centers'][:,0]
EUCLIDEAN=np.linalg.norm(MU-Q,axis=1)
np.testing.assert_allclose(-EUCLIDEAN,BASE['scores'])
display(pd.DataFrame({'vowel':LABELS,'Euclidean':EUCLIDEAN}))
TEMPLATE_MODEL,TEMPLATE_META=load_model(CFG,best_baseline('bt1',CFG),all_train=True)
emit(plots.templates(TEMPLATE_MODEL,TEMPLATE_META,'fft'),CFG,'05_five_all_train_fft_templates')
RR,AA=plots.training_arrays(BASE,CFG)
lab=INP['truth'] or 'a';selected=[i for i,row in enumerate(RR) if row['label_id']==lab]
speakers=sorted({RR[i]['speaker_id'] for i in selected})
speaker_means=np.array([np.mean([AA[i].mean(0) for i in selected if RR[i]['speaker_id']==s],axis=0) for s in speakers])
np.testing.assert_allclose(speaker_means.mean(0),BASE['model']['centers'][LABELS.index(lab),0],atol=1e-12)
display(pd.DataFrame({'speaker':speakers,'spectrum_norm':np.linalg.norm(speaker_means,axis=1)}))
'''),md('''**Nhận xét.** Năm vector trên hình dùng toàn bộ tập train và được ghi all-train. Phép kiểm tra trung bình và khoảng cách của query dùng đúng model đã tạo prediction, có thể là held-out fold nếu AUDIO_PATH thuộc train. Không gắn nhãn all-train thành held-out.'''),section(5,'Vì sao chuẩn hóa phổ giúp giảm phụ thuộc mức thu?'),md(r'''
Raw magnitude tăng theo gain nên Euclidean phụ thuộc biên độ. Normalize-before-average và average-before-normalize khác nhau:
\[\overline{\hat X}=\frac1M\sum_m\frac{X_m}{\|X_m\|_2},\qquad \hat q=\frac{\frac1M\sum_mX_m}{\|\frac1M\sum_mX_m\|_2}.\]
Final dùng utterance L2 trước speaker/class mean, rồi chuẩn hóa template lớp. Với unit vectors, \(\|u-v\|_2^2=2-2u^Tv\); Euclidean và cosine trên cùng unit vectors cho cùng quyết định, không phải hai cải tiến độc lập.
'''),code('''
emit(plots.fft_gain(INP,FINAL,CFG),CFG,'06_gain_normalization')
q=FINAL['features'].mean(0);mu=FINAL['model']['centers'][:,0]
np.testing.assert_allclose(np.linalg.norm(mu-q,axis=1)**2,2-2*(mu@q),atol=1e-12)
display(pd.DataFrame({'vowel':LABELS,'unit_Euclidean':np.linalg.norm(mu-q,axis=1),'cosine':mu@q}))
GAIN_ROWS=[]
for gain in [.5,1.,2.]:
    test_input,test_results=infer(dict(CFG,audio_path=INP['path'],gain=gain,add_noise=False))
    for rr in test_results:GAIN_ROWS.append(dict(gain=gain,method=rr['method'],prediction=rr['prediction']['pred_label_id'],costs=(-rr['scores']).tolist()))
display(pd.DataFrame(GAIN_ROWS))
emit(plots.scores(RESULTS),CFG,'07_actual_query_scores')
'''),md('''Gain invariance trên cùng crop/grid là tính chất toán học; bảng phía trên chạy lại detector end-to-end. Peak/RMS, per-frame L2 và cepstral envelope trong phần development là đối chứng cùng Histogram. Cepstral có thể tăng clean nhưng giảm robustness; final giữ phương án đơn giản FFT512. Không quy cả mức tăng cho riêng một bước normalization.''')]
        cells+=final_sections(task,6)
    else:
        cells += [section(3,'Từ waveform đến MFCC13'),md(r'''
Giữ đúng production convention: loại DC → pre-emphasis0.97 → frame30/hop10 ms → Hamming → power FFT512 →26 HTK Mel filters → natural log có floor → DCT-II ortho →13 hệ số c0…c12. Các chi tiết này là assumptions được khai báo, không nhận là numerical reproduction duy nhất của tài liệu.

Mel scale \(m(f)=2595\log_{10}(1+f/700)\). Mel bank tập trung nhiều filters ở tần số thấp. Frame minh họa phải thực sự thuộc vùng ổn định; intermediate arrays được kiểm tra với production feature extraction.
'''),code('''
TRACE=mfcc_trace(INP,FINAL,CFG)
for i,figure in enumerate(plots.mfcc_steps(INP,FINAL,CFG)):
    emit(figure,CFG,'04_mfcc_steps_'+str(i))
np.testing.assert_allclose(dct(TRACE['logmel'],type=2,axis=0,norm='ortho')[:13].T,TRACE['mfcc'],atol=1e-12)
assert TRACE['mfcc'].shape[1]==13
print('Stable frame index:',int(TRACE['indices'][len(TRACE['indices'])//2]))
display(pd.DataFrame({'stage':['power','Mel bank','log-Mel','MFCC13','selected MFCC'],
    'shape':[TRACE['magnitude'].shape,TRACE['bank'].shape,TRACE['logmel'].shape,TRACE['mfcc'].shape,FINAL['features'].shape]}))
'''),section(4,'Baseline K1 và K-means K2–5'),md(r'''
K1: mean các frame của utterance, mean theo người nói, rồi mean theo lớp. K2–5: chạy K-means **riêng từng lớp trên tất cả stable MFCC frames của train speakers**, không chỉ utterance means. Query baseline vẫn là mean MFCC13; so với5×K centroids bằng Euclidean nhỏ nhất.
\[\hat c=\arg\min_c\min_{k\le K}\|\bar q-\mu_{c,k}\|_2.\]
K1 là phương pháp cơ bản; K2–5 là phần K-means nâng cao của đề. K tốt nhất phải đọc từ bảng của tập đang báo cáo, không mặc định K2 tốt nhất vì final dùng K2.
'''),code('''
K1,META1=load_model(CFG,'baseline_mfcc_1',all_train=True)
emit(plots.templates(K1,META1,'mfcc'),CFG,'05_five_all_train_mfcc_means')
Q=BASE['features'].mean(0);C=BASE['model']['centers']
DIST=np.linalg.norm(Q-C,axis=-1)
np.testing.assert_allclose(-DIST.min(1),BASE['scores'])
display(pd.DataFrame(DIST,index=LABELS,columns=['centroid_'+str(i+1) for i in range(DIST.shape[1])]))
display(pd.DataFrame(BASE['model']['diagnostics'])[['label','speaker','file_id','frames','counts']])
emit(cluster_view(BASE,CFG),CFG,'06_kmeans_pca_illustration')
display(parameters(CFG))
print('Baseline tốt nhất trên development:',best_baseline('bt2',dict(CFG,result_set='development')))
print('Baseline tốt nhất trên tập đang báo cáo:',best_baseline('bt2',CFG))
'''),md('''PCA chỉ minh họa training frames/centroids; classifier tính khoảng cách trong13 chiều MFCC gốc. Hình năm vector MFCC dùng K1 all-train, không thay bằng10 hoặc20 centroids. Các centroids dùng giải thích query ở bảng khoảng cách là đúng model scope của query.'''),section(5,'StandardScaler: cân bằng thang đo các hệ số'),md(r'''
Tọa độ có phương sai lớn dễ chi phối Euclidean và K-means. Với train mean \(\mu_j\), standard deviation \(s_j\): \(z_j=(x_j-\mu_j)/s_j\). Scaler fit trên train frames; query và test chỉ transform. Không fit lại trên query.
'''),code('''
emit(plots.scaling(INP,FINAL,CFG),CFG,'07_train_only_scaling')
display(pd.DataFrame({'coefficient':range(13),'train_mean':FINAL['model']['scaler'].mean_,
    'train_std':FINAL['model']['scaler'].scale_}))
print('Scaler fit IDs:',len(FINAL['model']['scaler_fit_ids']),'; model train IDs:',len(FINAL['model']['train_ids']))
assert set(FINAL['model']['scaler_fit_ids'])==set(FINAL['model']['train_ids'])
'''),section(6,'Suppress c0: loại thành phần mức phổ chung'),md(r'''
Nếu gain dương g và cùng crop/grid, power tăng theo g², log-Mel thêm hằng số2 ln(g). DCT đưa thành phần hằng vào c0 trong điều kiện lý tưởng. c0 là thành phần trung bình log-Mel theo chuẩn hóa DCT, **không đơn giản là log tổng năng lượng waveform**.

Final vẫn trích xuất MFCC13, StandardScaler rồi đặt c0=0; không mô tả baseline thành MFCC12. Tính bất biến lý tưởng không tự chứng minh E2E robustness khi detector/floor thay đổi.
'''),code('''
emit(plots.c0_gain(INP,FINAL,CFG),CFG,'08_c0_gain_fixed_grid')
COORD=coordinates(FINAL['model'],FINAL['features'])
assert np.all(COORD[:,0]==0)
display(pd.DataFrame({'coefficient':range(13),'query_raw_mean':FINAL['features'].mean(0),
    'scaled_suppressed_mean':COORD.mean(0)}))
GAIN_ROWS=[]
for gain in [.5,1.,2.]:
    g_input,g_results=infer(dict(CFG,audio_path=INP['path'],gain=gain,add_noise=False))
    for rr in g_results:GAIN_ROWS.append(dict(gain=gain,method=rr['method'],prediction=rr['prediction']['pred_label_id'],costs=(-rr['scores']).tolist()))
display(pd.DataFrame(GAIN_ROWS))
'''),section(7,'Hard Frame-wise Matching trên cùng centroids'),md(r'''
Với query frames z và prototypes của từng lớp:
\[D_{t,c,k}=\|z_t-\mu_{c,k}\|_2^2,\qquad J_c=\frac1T\sum_t\min_kD_{t,c,k},\quad \hat c=\arg\min_cJ_c.\]
Hard lấy centroid gần nhất **trong từng class cho từng frame**, rồi trung bình. Đây không phải mô hình thứ tự thời gian. So với mean-query phải giữ cùng scaler,c0 policy và exact same K2 centroids.

Với K1, \(\operatorname{mean}_t\|z_t-\mu_c\|^2=\|\bar z-\mu_c\|^2+\operatorname{mean}_t\|z_t-\bar z\|^2\); phần sau không phụ thuộc class nên hai cách có cùng quyết định. Khi K>1, min và mean không hoán đổi được.
'''),code('''
MATCH=matching_costs(FINAL['model'],FINAL['features'])
np.testing.assert_allclose(-MATCH['hard_squared'],FINAL['scores'],atol=1e-12)
emit(plots.hard_matching(INP,FINAL,CFG),CFG,'09_frame_prototype_distances')
display(pd.DataFrame({'vowel':LABELS,'same_centroids_mean_Euclidean':MATCH['mean_euclidean'],
    'same_centroids_hard_squared':MATCH['hard_squared']}))
print('Mean decision:',LABELS[MATCH['mean_euclidean'].argmin()],'; Hard decision:',LABELS[MATCH['hard_squared'].argmin()])
z=MATCH['query'];mu=FINAL['model']['centers'][:,0,:]
LEFT=((z[:,None,:]-mu[None,:,:])**2).sum(-1).mean(0)
RIGHT=((z.mean(0)-mu)**2).sum(-1)+((z-z.mean(0))**2).sum(-1).mean()
np.testing.assert_allclose(LEFT,RIGHT,atol=1e-10)
'''),md('''Hai đường native cost dùng phép tổng hợp/đơn vị khác nhau; chỉ argmin trong từng phương pháp có ý nghĩa. Heatmap dùng đúng query và centroids đã tạo prediction. Matching là một phần của composite final; các đối chứng development cùng K và c0 policy mới có thể cô lập đóng góp của từng bước.''')]
        cells+=final_sections(task,8)
    # Reader-facing levels follow the DOCX; algorithms/checkpoints stay unchanged.
    if fft:
        levels='''### Phân biệt cơ bản, khảo sát theo đề và cải tiến

| Mức trình bày | Phương pháp | Vai trò |
|---|---|---|
| Cơ bản | Histogram → 1/3 giữa → Raw FFT → mean utterance/speaker/class → Euclidean | Phương pháp nhận dạng BT1 theo đề |
| Khảo sát theo đề | Cùng phương pháp cơ bản, NFFT=512/1024/2048 | Đề BT1 không có thuật toán nâng cao riêng; thay NFFT là khảo sát bắt buộc, không phải đóng góp cải tiến |
| Cải tiến của nhóm | FFT512 + Utterance/Class L2 | Phương án đã khóa; đánh giá riêng với Raw FFT |

Histogram là phương pháp cơ sở từ tài liệu. Official: Raw FFT đạt 56/70 ở cả ba NFFT; L2 đạt 61/70. NFFT512 được dùng khi các baseline đồng hạng.
'''
        replacements={'Baseline: utterance → speaker → class → Euclidean':'Cơ bản theo đề: utterance → speaker → class → Euclidean','FFT magnitude và zero-padding':'Khảo sát NFFT theo đề: FFT magnitude và zero-padding','Vì sao chuẩn hóa phổ giúp giảm phụ thuộc mức thu?':'Cải tiến của nhóm: chuẩn hóa Utterance/Class L2'}
        methods="[(f'baseline_fft_{n}','Cơ bản · khảo sát NFFT theo đề') for n in [512,1024,2048]]+[('fft_utterance_l2','Cải tiến · Utterance/Class L2')]"
    else:
        levels='''### Phân biệt cơ bản, nâng cao theo đề và cải tiến

| Mức trình bày | Phương pháp | Vai trò |
|---|---|---|
| Cơ bản | Raw MFCC13 Mean K1: một vector trung bình cho mỗi nguyên âm | Mục 2c–2d và mục 3 cơ bản trong DOCX |
| Nâng cao theo đề | Raw MFCC13 + K-means trên toàn bộ stable train frames, K=2/3/4/5; mean-query Euclidean | Phần nâng cao có sẵn trong đề; K4 là phương án trình bày chính, không nhận K-means là đóng góp mới |
| Cải tiến của nhóm | StandardScaler → Suppress c0 → Hard Frame-wise K2 | Phương án đã khóa; giữ tên cải tiến cho ý tưởng được nghiên cứu, không khẳng định tốt hơn trên official test |

Official: cơ bản K1 đạt 55/70; nâng cao K4 đạt 64/70; cải tiến Hard K2 đạt 60/70. K4 tốt nhất trong bảng K2–5 theo yêu cầu báo cáo của đề. Development chọn phương pháp và official báo cáo kết quả có vai trò riêng.

**Phương án bàn giao đã chốt:** Raw MFCC13 Mean K4 và Suppress c0 + Hard K2. Thử nghiệm Mean K2 sau đánh giá đã được rút khỏi phương án bàn giao; kết quả nghiên cứu được giữ riêng trong báo cáo, không thay vào bảng kết quả chính.
'''
        replacements={'Baseline K1 và K-means K2–5':'Cơ bản K1 và nâng cao theo đề K-means K2–5','StandardScaler: cân bằng thang đo các hệ số':'Cải tiến của nhóm 1: StandardScaler','Suppress c0: loại thành phần mức phổ chung':'Cải tiến của nhóm 2: Suppress c0','Hard Frame-wise Matching trên cùng centroids':'Cải tiến của nhóm 3: Hard Frame-wise K2'}
        methods="[('baseline_mfcc_1','Cơ bản · Mean K1')]+[(f'baseline_mfcc_{k}','Nâng cao theo đề · K-means') for k in [2,3,4,5]]+[('mfcc_suppress_c0','Cải tiến · Suppress c0 + Hard K2')]"
    cells.insert(1,md(levels))
    explanation='''### Đọc kết quả huấn luyện và kiểm thử

**Train** là kết quả chấm lại 140 file đã dùng fit mô hình all-train, nên không đại diện cho dữ liệu mới. **Cross-Validation (CV)** là dự đoán ngoài fold trên cùng 140 file, tách người nói; scaler, centroid và hiệu chỉnh Histogram chỉ dùng phần train của mỗi fold. **Test** là 70 file từ 14 người nói riêng, áp dụng checkpoint all-train. Không trộn ba giao thức hoặc diễn giải Train là validation.
'''
    if fft:
        explanation+='''
Raw FFT đạt 102/140 trên Train, 100/140 qua CV và 56/70 trên Test; L2 FFT512 đạt 127/140, 125/140 và 61/70. Cả CV và Test đều ủng hộ chuẩn hóa L2 trong lần đánh giá này. Biên độ có thể chi phối Euclidean của phổ thô; L2 giảm ảnh hưởng đó. Tăng NFFT không tự tạo thêm thông tin từ cùng frame 30 ms.
'''
    else:
        explanation+='''
| Phương án bàn giao | Train (chấm lại dữ liệu fit) | CV tách người nói | Test |
|---|---|---|---|
| Cơ bản Mean K1 | 107/140 = 76,43% | 105/140 = 75,00% | 55/70 = 78,57% |
| Nâng cao theo đề Mean K4 | 132/140 = 94,29% | 112/140 = 80,00% | 64/70 = 91,43% |
| Cải tiến của nhóm Hard K2 | 135/140 = 96,43% | 128/140 = 91,43% | 60/70 = 85,71% |

K-means biểu diễn nhiều vùng giọng bằng nhiều centroid, nên K4 mạnh hơn mốc cơ bản K1. Đây là nâng cao được đề mô tả sẵn. Hard K2 tốt hơn K4 trên Train và CV, nhưng giảm 4 file đúng trên Test; không thể khẳng định cải tiến thắng trên dữ liệu chưa thấy. K4 được giữ làm phương án nâng cao để báo cáo đúng bảng K2–5 của đề, không dùng điểm test để điều chỉnh lại thuật toán.

StandardScaler thay đổi trọng số tương đối của các hệ số trong khoảng cách. Bỏ c0 giảm phụ thuộc mức thu nhưng cũng có thể bỏ thông tin hữu ích; Hard Matching giữ sự biến thiên frame nhưng có thể nhạy với frame bất thường. Đây là các giả thuyết giải thích chênh lệch, không phải kết luận nhân quả từ lỗi từng file test. CV và Test chứa các nhóm người nói khác nhau; chỉ 70 mẫu test nên không kỳ vọng thứ hạng luôn trùng nhau. Đối chứng development mới có thể tách đóng góp scaling, c0, K và matching.

**Chốt trình bày:** giữ Mean K4 và Hard K2. Mean K2 sau nghiên cứu đạt 59/70 trong lượt post-evaluation được cho phép, đã được rút khỏi phương án bàn giao. Kết quả đó nằm riêng trong báo cáo nghiên cứu, không thay thế kết quả official ban đầu hoặc được gọi là blind test.
'''
    cells.insert(2,md(explanation))
    for cell in cells:
        if cell['cell_type']=='markdown':
            for before,after in replacements.items():cell['source']=cell['source'].replace(before,after)
        elif 'main_evaluation(CFG)' in cell['source']:
            cell['source']=cell['source'].replace('display(parameters(CFG))',f"METHOD_LEVELS={methods}\nLEVEL_TABLE=stats([name for name,level in METHOD_LEVELS],CFG)\nLEVEL_TABLE.insert(0,'Mức',[level for name,level in METHOD_LEVELS])\ndisplay(LEVEL_TABLE)\ndisplay(parameters(CFG))")
            cell['source']="from xltn.presentation.overview import train_test_records\nTRAIN_TEST=pd.DataFrame(train_test_records(CFG['task'],CFG)).drop(columns='method_id')\nTRAIN_TEST.columns=['Mức','Phương pháp','Train đúng/tổng','Train %','CV đúng/tổng','CV %','Test đúng/tổng','Test %','Macro-F1 test']\ndisplay(TRAIN_TEST.round(4))\n"+cell['source']
    return dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python (XLTN)',language='python'),language_info=dict(name='python',version='3.11'),xltn_delivery=dict(frontend='H1',official_results=True,retrain=False)),cells=polish(cells,task))

if __name__=='__main__':
    for task,name in [('bt1','01_BT1_FFT_Vowel_Recognition.ipynb'),('bt2','02_BT2_MFCC_Vowel_Recognition.ipynb')]:
        data=build(task);Path('notebooks',name).write_text(json.dumps(data,ensure_ascii=False,indent=1)+'\n');print(name,len(data['cells']))
