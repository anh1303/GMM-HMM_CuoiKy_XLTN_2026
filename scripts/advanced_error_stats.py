"""Descriptive OOF error associations, not causal explanations."""
from advanced_research import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Research();ac=read_json(OUT/'analysis/acoustic_all.json');lookup={a['file_id']:a for a in ac};names=['fft_combined','mfcc_combined','mfcc_soft_tau10.0'];stats=[];details=[]
for name in names:
 pred=read_csv(r.folder(name)/'predictions.csv')
 for p in pred:
  a=lookup[p['file_id']];fold=int(p['fold_id']);train=[q['f0_median_hz'] for q in ac if q['fold']!=fold and q['label']==a['label'] and q['f0_median_hz'] is not None];reference=float(np.median(train)) if train else None;f0=a['f0_median_hz'];details.append(dict(method=name,file_id=p['file_id'],label=a['label'],correct=p['correct']=='True',fold=fold,f0_hz=f0,abs_f0_difference_from_train_class_median=abs(f0-reference) if f0 is not None and reference is not None else None,rms=a['rms'],relative_score_margin=float(p['margin'])/(abs(float(p['score_top1']))+abs(float(p['score_top2']))+1e-12)))
 for ok in [True,False]:
  d=[a for a in details if a['method']==name and a['correct']==ok];f=[a['abs_f0_difference_from_train_class_median'] for a in d if a['abs_f0_difference_from_train_class_median'] is not None];stats.append(dict(method=name,correct=ok,n=len(d),accepted_f0_n=len(f),median_abs_f0_difference_hz=float(np.median(f)) if f else None,median_rms=float(np.median([a['rms'] for a in d])),median_relative_margin=float(np.median([a['relative_score_margin'] for a in d]))))
write_json(OUT/'analysis/error_associations.json',stats);write_json(OUT/'analysis/error_details.json',details)
p=Path('reports/bt1_bt2/ACOUSTIC_ERROR_ANALYSIS.md');text=p.read_text()+'\n## Liên hệ mô tả với lỗi OOF\n\nF0 reference là median của cùng class trên fold train; mỗi validation file chỉ so với reference đó. Đây là phân tích hậu nghiệm trên một tập nhỏ, không chứng minh F0 hoặc loudness gây lỗi. Relative margin chia margin cho tổng trị tuyệt đối hai score đầu để bỏ đơn vị thô; dù vậy score definitions vẫn khác nhau.\n\n|Method|Correct group|N|F0 available|Median absolute F0 offset Hz|Median RMS|Median relative margin|\n|---|---|---:|---:|---:|---:|---:|\n'
for s in stats:text+=f"|{s['method']}|{s['correct']}|{s['n']}|{s['accepted_f0_n']}|{s['median_abs_f0_difference_hz']}|{s['median_rms']:.5f}|{s['median_relative_margin']:.4f}|\n"
text+='\nTrain-only within/between distance ratios (median over five folds):\n\n'
ratios=read_csv(OUT/'analysis/train_distance_diagnostics.csv')
for name in ['fft_N512','fft_combined','fft_cep_2.0ms']:
 d=[float(q['within_between_ratio']) for q in ratios if q['method']==name];text+=f'- {name}: {np.median(d):.4f}.\n'
text+='\nPhổ làm trơn có thể đổi tỷ số distance nhưng không cải thiện OOF trong lượt này. Không dùng thống kê train để thay cho kết quả recognition. Chưa có manual review xác nhận lỗi nhãn, F0 hay formant; đây là giới hạn của phân tích acoustic.\n';p.write_text(text)
fig,axes=plt.subplots(1,2,figsize=(12,4))
for i,name in enumerate(names):
 for ok,color,offset in [(True,'tab:blue',-.12),(False,'tab:red',.12)]:
  d=[a for a in details if a['method']==name and a['correct']==ok];f=[a['abs_f0_difference_from_train_class_median'] for a in d if a['abs_f0_difference_from_train_class_median'] is not None];axes[0].scatter([i+offset]*len(f),f,s=12,alpha=.5,color=color);axes[1].scatter([i+offset]*len(d),[a['relative_score_margin'] for a in d],s=12,alpha=.5,color=color)
for ax in axes:ax.set_xticks(range(3),['FFT-L2','MFCC incumbent','MFCC soft K4']);ax.set_ylim(bottom=0)
axes[0].set_ylabel('Absolute F0 offset from fold-train class median (Hz)');axes[1].set_ylabel('Relative score margin');fig.suptitle('Blue correct / red errors; exploratory associations');fig.tight_layout()
for ext in ['png','svg']:fig.savefig(OUT/'figures'/('error_associations.'+ext),dpi=180)
plt.close(fig)
print('Error associations written')
