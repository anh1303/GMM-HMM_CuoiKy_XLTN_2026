"""Explicit single-factor pair tables; no model changes."""
from advanced_research import *
import csv
r=Research();hard=read_json(OUT/'stage_selection.json')['capacity_selected'];contrasts=[]
for name in r.summaries:
 if name.startswith('fft_cep'):base='fft_N512'
 elif name.startswith('mfcc_capacity_'):base='mfcc_combined'
 elif name in ['mfcc_soft_tau0.1','mfcc_soft_tau1.0','mfcc_soft_tau10.0','mfcc_fisher_score','mfcc_robust_scaler','mfcc_c0_suppressed']:base=hard
 elif name=='mfcc_soft_K3_tau10':base='mfcc_combined'
 elif 'without_' in name:base='mfcc_soft_tau10.0'
 else:continue
 a={p['file_id']:p for p in read_csv(r.folder(base)/'predictions.csv')};b=read_csv(r.folder(name)/'predictions.csv');pairs=[]
 for p in b:
  old=a[p['file_id']];pairs.append(dict(file_id=p['file_id'],speaker_id=p['speaker_id'],fold=p['fold_id'],before=old['pred_label_id'],after=p['pred_label_id'],delta=int(p['correct']=='True')-int(old['correct']=='True')))
 write_csv(OUT/'matched_controls'/f'{base}_to_{name}.csv',pairs);contrasts.append(dict(before=base,after=name,delta_pp=100*sum(p['delta'] for p in pairs)/140,gained=sum(p['delta']==1 for p in pairs),lost=sum(p['delta']==-1 for p in pairs),per_fold=[dict(fold=f,delta_pp=100*sum(p['delta'] for p in pairs if int(p['fold'])==f)/sum(int(p['fold'])==f for p in pairs)) for f in range(5)]))
write_json(OUT/'matched_controls/summary.json',contrasts)
p=Path('reports/bt1_bt2/ADVANCED_RESEARCH_REPORT.md');t=p.read_text();t+='\n## Matched single-factor controls\n\nCommon-family paired summary phía trên dùng incumbent làm mốc chung. Bảng sau dùng control đúng cho từng ablation:\n\n|Before|After|Delta pp|Gained|Lost|\n|---|---|---:|---:|---:|\n'
for c in contrasts:t+=f"|{c['before']}|{c['after']}|{c['delta_pp']:+.2f}|{c['gained']}|{c['lost']}|\n"
t+='\n[Paired từng file và fold](../../experiments/bt1_bt2/advanced_v1/matched_controls/summary.json). RobustScaler K4 tăng một mẫu so K4 hard, còn so incumbent K3 tăng hai mẫu; hai contrast không được đánh đồng.\n';p.write_text(t)
# Full fold score distributions and numerical buffer sizes, excludes metadata strings.
model_sizes=[]
for name in list(DISPLAY)+list(r.summaries):
 for fold in range(5):
  model=r.model(name,fold);arrays=[model['centers']]
  if model.get('weights') is not None:arrays.append(np.asarray(model['weights']))
  if model['scaler'] is not None:
   for attr in ['mean_','var_','scale_','center_']:
    v=getattr(model['scaler'],attr,None)
    if v is not None:arrays.append(np.asarray(v))
  model_sizes.append(dict(method=name,fold=fold,numeric_buffer_bytes=sum(a.nbytes for a in arrays),checkpoint_bytes=(r.folder(name)/f'fold{fold}.pkl').stat().st_size))
write_csv(OUT/'model_buffer_sizes.csv',model_sizes)
# Fix multiple Markdown tables separated by a blank line in comparison.
p=Path('reports/bt1_bt2/FINAL_CANDIDATE_COMPARISON.md');t=p.read_text().replace('\n|Method|','\n\n|Method|').replace('\n|Contribution|','\n\n|Contribution|');p.write_text(t)
print('Matched controls and buffer sizes written')
