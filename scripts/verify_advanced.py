"""Focused acceptance for new methods/benchmark; no fitting or official-test reads."""
from pathlib import Path
import sys,json,hashlib,pickle,re,ast
import numpy as np
from xltn.artifacts import *
from xltn.data import load_folds
from xltn.evaluation import aggregate_folds
from xltn.bt2 import advanced as mfa
from advanced_research import ROOT,OLD,OUT,DSP,LABELS,CONDITIONS
checks=[]
def check(name,yes):
 checks.append(dict(name=name,status='PASS' if yes else 'FAIL'))
 if not yes:raise AssertionError(name)
rows=read_csv('preflight/manifests/train_vowels.csv');folds=load_folds('preflight/manifests/proposed_vowel_folds.csv',rows);ids={r['file_id'] for r in rows}
for e in read_json('reports/phase02_03_artifact_index.json'):check('historical immutable '+e['path'],sha256(e['path'])==e['sha256'])
# Source/HMM/preparation artifacts from prior immutable index; current top-level trackers are later versions.
for e in read_json('reports/phase01/phase01_artifact_index.json'):
 if e['path'].startswith(('experiments/phase01/','src/xltn/','reports/phase01/')):check('preparation immutable '+e['path'],sha256(e['path'])==e['sha256'])
clean=read_json(OUT/'all_clean_summaries.json');new=read_json(OUT/'summaries.json');total=0
for name,s in clean.items():
 folder=OLD/name if (OLD/name/'summary.json').exists() else OUT/'clean'/name
 p=read_csv(folder/'predictions.csv');check(name+' all140OOF',len(p)==140 and {z['file_id'] for z in p}==ids);m=aggregate_folds(p,LABELS);check(name+' recompute metrics',m['accuracy']==s['accuracy'] and m['macro_f1']==s['macro_f1'])
 for f in range(5):
  model=pickle.loads((folder/f'fold{f}.pkl').read_bytes());train={r['file_id'] for r in rows if folds[r['file_id']]!=f};check(name+f' fold{f} train IDs',set(model['train_ids'])==train);check(name+f' finite centers{f}',np.isfinite(model['centers']).all());check(name+f' no scaler leakage{f}',not model['scaler_fit_ids'] or set(model['scaler_fit_ids'])==train)
  if s.get('reuse'):
   refname=s['reuse'];ref=OLD/refname if (OLD/refname/'summary.json').exists() else OUT/'clean'/refname;other=pickle.loads((ref/f'fold{f}.pkl').read_bytes());check(name+f' exact centroid reuse{f}',np.array_equal(model['centers'],other['centers']))
 for cond in CONDITIONS:
  folder=OUT/'robustness'/name/cond;records=read_csv(folder/'predictions.csv');m=aggregate_folds(records,LABELS);stored=read_json(folder/'metrics.json');check(name+cond+' full metrics',len(records)==140 and {p['file_id'] for p in records}==ids and m['accuracy']==stored['accuracy'] and m['failure_count']==stored['failure_count']);total+=len(records)
  check(name+cond+' fold identity',all(folds[z['file_id']]==int(z['fold_id']) for z in records))
# Corruption provenance, achieved SNR and no hard clipping. No audio from test dirs.
for p in (OUT/'corruptions').rglob('*.npz'):
 md=read_json(p.with_suffix('.json'))
 with np.load(p) as z:y=z['audio']
 check('corruption hash '+str(p),hashlib.sha256(y.tobytes()).hexdigest()==md['audio_array_sha256'] and np.isfinite(y).all());check('train-only corruption '+p.stem,p.stem in ids and not md['hard_clipped'])
 if md['achieved_snr'] is not None:check('SNR target '+str(p),abs(md['achieved_snr']-float(md['condition'][3:]))<1e-10)
for f in range(5):
 w=read_json(OUT/'weights'/f'fold{f}.json');check('Fisher foldtrain IDs'+str(f),set(w['fit_ids'])=={r['file_id'] for r in rows if folds[r['file_id']]!=f});check('Fisher finite mean1'+str(f),np.isfinite(w['weights']).all() and abs(np.mean(w['weights'])-1)<1e-12)
for t in ['bt1','bt2']:check('focused tests '+t,'\nOK' in Path(f'reports/bt1_bt2/advanced_logs/{t}_tests.log').read_text())
for task,name in [('mfcc','mfcc_soft_tau10.0'),('fft','fft_combined')]:
 p=read_csv(OUT/'cli_smoke'/task/'predictions.csv');folder=OLD/name if (OLD/name/'summary.json').exists() else OUT/'clean'/name;ref={r['file_id']:r for r in read_csv(folder/'predictions.csv')};check('advanced CLI '+task,len(p)==2 and all(z['status']=='PASS' and z['pred_label_id']==ref[z['file_id']]['pred_label_id'] for z in p))
for p in Path('src/xltn').rglob('*.py'):ast.parse(p.read_text())
for p in Path('reports/bt1_bt2').glob('*.md'):
 for link in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',p.read_text()):
  if link.startswith(('http:','https:','#')):continue
  check('link '+str(p)+':'+link,(p.parent/link).exists())
# Record current provenance, including auxiliary controls / final all-train refit implementation.
files=list(Path('src/xltn/bt1').glob('*.py'))+list(Path('src/xltn/bt2').glob('*.py'))+list(Path('scripts').glob('*advanced*.py'))
write_json(OUT/'final_provenance.json',dict(environment=environment(),sources={str(p):sha256(p) for p in files},manifest_sha256=sha256('preflight/manifests/train_vowels.csv'),fold_sha256=sha256('preflight/manifests/proposed_vowel_folds.csv'),historical_index_sha256=sha256('reports/phase02_03_artifact_index.json'),guard=read_json(OUT/'guard.json'),official_test_audio_reads=0,scope='provisional train CV and evaluation-only corruption; frozen clean checkpoints reused'))
write_json('reports/bt1_bt2/advanced_verification.json',dict(status='PASS',checks_count=len(checks),checks=checks,clean_configurations=len(clean),new_clean_configurations=len(new),condition_count=6,benchmark_prediction_rows=total,focused_tests=4,official_test_audio_reads=0))
print('PASS',len(checks),'checks;',len(clean),'configs;',total,'benchmark predictions')
