"""Focused evidence checks, no training or official audio."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from vowel_recognition import *
from xltn.evaluation import aggregate_folds
import re,shutil
rows=read_csv('preflight/manifests/train_vowels.csv');folds=load_folds('preflight/manifests/proposed_vowel_folds.csv',rows);summaries=read_json(OUT/'summaries.json');checks=[]
def check(name,yes):
 checks.append(dict(name=name,pass_=bool(yes)))
 if not yes:raise AssertionError(name)
for s in summaries:
 folder=OUT/s['id'];p=read_csv(folder/'predictions.csv');m=aggregate_folds(p,LABELS);check(s['id']+' coverage',len(p)==140 and {r['file_id'] for r in p}=={r['file_id'] for r in rows});check(s['id']+' metrics',m['accuracy']==s['accuracy'] and m['macro_f1']==s['macro_f1'] and m['failure_count']==0)
 for fold in range(5):
  model=pickle.loads((folder/f'fold{fold}.pkl').read_bytes());tr={r['file_id'] for r in rows if folds[r['file_id']]!=fold};check(s['id']+f' train{fold}',set(model['train_ids'])==tr);check(s['id']+f' scaler{fold}',not model['scaler_fit_ids'] or set(model['scaler_fit_ids'])==tr);check(s['id']+f' finite{fold}',np.isfinite(model['centers']).all())
  if s['centroid_reuse']:
   old=pickle.loads((OUT/s['centroid_reuse']/f'fold{fold}.pkl').read_bytes());check(s['id']+f' exact same centers{fold}',np.array_equal(model['centers'],old['centers']))
# Protected earlier experiment artifacts and reports from their previously saved hashes.
old=read_json('reports/phase01/phase01_artifact_index.json');check('Phase01 artifact hash preservation',all(sha256(e['path'])==e['sha256'] for e in old if e['path'].startswith(('reports/phase01/','experiments/phase01/','src/'))))
check('Phase00 unchanged',all(sha256(p)==h for p,h in read_json('experiments/phase01/phase01_v2/protected_phase00_before.json').items()))
check('focused tests PASS','\nOK' in Path('/private/tmp/xltn23_tests.log').read_text())
for p in list(Path('reports/phase02').glob('*.md'))+list(Path('reports/phase03').glob('*.md')):
 for link in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',p.read_text()):check('link '+link,(p.parent/link).exists())
# Hash exact source requirements and record full current DOCX extraction.
doc=next(Path('docs').glob('K23*.docx'))
with zipfile.ZipFile(doc) as z:
 xml=ET.fromstring(z.read('word/document.xml'));text='\n'.join(''.join(p.itertext()) for p in xml.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t'))
Path('reports/phase02/exam_source.txt').write_text(text)
write_json('reports/phase02_03_acceptance.json',dict(status='PASS',checks=checks,configurations=len(summaries),prediction_rows=140*len(summaries),official_test_audio_reads=0,source_documents={str(p):sha256(p) for p in [doc,Path('plan/MASTER_EXPERIMENT_PLAN.md'),Path('reports/phase01/PHASE_01_REPORT.md'),Path('reports/phase01/phase01_status.json')]},notes='No rerun of Phase00/01, saved artifacts immutable; GUI/manual review pending'))
for p in Path('reports').glob('phase0[23]'):
 shutil.copy('/private/tmp/xltn23_tests.log',p/'focused_tests.log')
shutil.copy('/private/tmp/xltn23.log','reports/phase02/cv_run.log')
print('PASS',len(checks),'checks')
