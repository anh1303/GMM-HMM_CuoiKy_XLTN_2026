"""Check refactor against saved evidence; no model fitting, audit or test audio."""
from pathlib import Path
import sys,ast,pickle,importlib,json
import numpy as np
from xltn.artifacts import *
from xltn.data import load_audio,load_folds
from xltn.common.vowel_features import features
sys.path.insert(0,str(Path('scripts').resolve()))
import vowel_recognition as old
ROOT=Path.cwd();checks=[]
def check(name,ok):
 checks.append(dict(name=name,status='PASS' if ok else 'FAIL'))
 if not ok:raise AssertionError(name)
for index in ['reports/phase01/phase01_artifact_index.json','reports/phase02_03_artifact_index.json']:
 for e in read_json(index):
  # Phase01 root tracker/index predates Phase23 updates; immutable phase-owned evidence only.
  if index.endswith('phase01_artifact_index.json') and e['path'].startswith('reports/') and not e['path'].startswith('reports/phase01/'):continue
  check('immutable '+e['path'],sha256(e['path'])==e['sha256'])
rows=read_csv('preflight/manifests/train_vowels.csv');folds=load_folds('preflight/manifests/proposed_vowel_folds.csv',rows);run=Path('experiments/phase02_03/v1');allbaseline=[]
# Reuse all mandatory checkpoints and stored features; predictions replay, no fit.
for task in ['bt1','bt2']:
 backend=importlib.import_module(f'xltn.{task}.model');index=read_json(f'experiments/{task}/historical_runs.json')
 for item in index['baselines']:
  summary=read_json(item['summary']);p=run/item['id'];pred={r['file_id']:r for r in read_csv(p/'predictions.csv')};n=0
  for fold in range(5):
   model=pickle.loads((p/f'fold{fold}.pkl').read_bytes());check(f'{item["id"]} fold{fold} train identity',set(model['train_ids'])=={r['file_id'] for r in rows if folds[r['file_id']]!=fold})
   for row in rows:
    if folds[row['file_id']]!=fold:continue
    a=old.features(load_audio(ROOT/row['relative_path'])[0],model['config']);s=backend.scores(model,a);np.testing.assert_array_equal(s,old.scores(model,a));guess=backend.LABELS[int(np.argmax(s))];check(item['id']+' prediction '+row['file_id'],guess==pred[row['file_id']]['pred_label_id']);n+=1
  check(item['id']+' full coverage',n==140);allbaseline.append(dict(id=item['id'],accuracy=summary['accuracy'],n=140,folds=5,status='REUSED_PARITY_PASS'))
for task in ['bt1','bt2']:
 for p in Path('src/xltn',task).glob('*.py'):
  t=p.read_text();check('no HMM dependency '+str(p),not any(v in t for v in ['xltn.bt3','xltn.bt4','xltn.acoustic','hmmlearn']))
for path in Path('src/xltn').rglob('*.py'):ast.parse(path.read_text())
for log in ['/private/tmp/restructure_bt1.log','/private/tmp/restructure_bt2.log']:check(log+' tests','\nOK' in Path(log).read_text())
write_json('reports/restructure_verification.json',dict(status='PASS',checks_count=len(checks),checks=checks,baselines=allbaseline,training_runs=0,official_test_audio_reads=0))
print('PASS',len(checks),'checks; 8 baseline configurations, 1120 OOF predictions replayed; no fitting')
