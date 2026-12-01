from pathlib import Path
import sys,shutil
sys.path.insert(0,str(Path(__file__).parent))
from vowel_recognition import *
ss=read_json(OUT/'summaries.json');by={s['id']:s for s in ss};sel=read_json(OUT/'selection.json')
# Additional exact controls for K1 and combined component contributions.
controls=[('mfcc_K1','mfcc_K1_framewise')]+[(s['id'],'mfcc_combined') for s in ss if s['id'].startswith('mfcc_combined_without_')]
lines=[]
for before,after in controls:
 a={r['file_id']:r for r in read_csv(OUT/before/'predictions.csv')};b=read_csv(OUT/after/'predictions.csv');pairs=[dict(file_id=r['file_id'],speaker_id=r['speaker_id'],fold=r['fold_id'],before=a[r['file_id']]['pred_label_id'],after=r['pred_label_id'],delta_correct=int(r['correct']=='True')-int(a[r['file_id']]['correct']=='True')) for r in b];write_csv(OUT/'controlled_pairs'/f'{before}_to_{after}.csv',pairs);lines.append(f"- {before} → {after}: {100*(by[after]['accuracy']-by[before]['accuracy']):+.2f}pp; gained {sum(p['delta_correct']==1 for p in pairs)}, lost {sum(p['delta_correct']==-1 for p in pairs)}.")
p=Path('reports/phase03/PHASE_03_REPORT.md');p.write_text(p.read_text()+'\n## Exact component controls\n\n'+'\n'.join(lines)+'\n\nThe primary paired summary uses selected K3 as common reference. K1 framewise has zero change against its actual K1 control. These extra pairs isolate components of the combined model.\n')
# Describe the observed evidence, including small-sample variation and negative results.
p=Path('reports/CONTRIBUTION_TRACKER.md');p.write_text(p.read_text()+'''\n\nPhase 02–03 conclusions: C01 D1 raw FFT is 89/140 versus90 baseline, so do not promote. C02 combined D2 alone is88/140 FFT and98/140 MFCC versus97; it becomes useful only conditionally in the selected MFCC combination. Flux-only87 and activity-only89/140 FFT provide no positive evidence. C04 per-frame L2 reaches113/140 vs90; log101/140, retain L2. C05 same-K3 framewise reaches121/140 vs97. C06 weighted K3 reaches87/140 vs97; reject current weighted variant. C07 train-only standardization reaches110/140 vs97. Combined MFCC125/140, leaving out framewise119, region121, scaler121. These outcomes concern this provisional CV protocol only, without CI or independent holdout.\n''')
p=Path('reports/phase02/PHASE_02_REPORT.md');p.write_text(p.read_text()+'''\n## Decision detail\n\nThe three NFFT baselines tie at90/140: choose512 for smaller vectors. `fft_combined` is exactly the L2-only configuration, because no region/detector factor improved the single-factor control; its name does not imply extra components. D1 gives89/140, D2 gives88, activity-only89, flux-only87. Retain L2 (113/140) over log1p (101/140). Refit models for all three baseline NFFT are available.\n''')
# Current exam and requirements already read; add source text and presentation QA artifact.
shutil.copy('/private/tmp/xltn23_contact.jpg','reports/phase03/figures_contact.jpg')
# CLI smoke checks use an already evaluated fold's validation file, never official test.
rows=read_csv('preflight/manifests/train_vowels.csv');folds=load_folds('preflight/manifests/proposed_vowel_folds.csv',rows);sample=[dict(r,split='validation') for r in rows if folds[r['file_id']]==0][:2];write_csv(OUT/'cli_validation_manifest.csv',sample)
print('Added controlled paired evidence and decisions')
