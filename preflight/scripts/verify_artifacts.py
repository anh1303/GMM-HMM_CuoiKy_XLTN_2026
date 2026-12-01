"""Final integrity checks: outputs, hashes, folds, logs and source immutability."""
from pathlib import Path
import json,csv,hashlib,subprocess,ast,re,pickle
import numpy as np
P=Path('preflight');checks=[]
def check(name,ok,detail=''):
 checks.append(dict(check=name,status='PASS' if ok else 'FAIL',detail=detail));assert ok,(name,detail)
def j(n):return json.loads((P/n).read_text())
def rows(n):return list(csv.DictReader((P/n).open()))
required=['PHASE_00_REPORT.md','phase00_status.json','source_inventory.md','data_audit.md','reference_runs.md','train_summary.csv','word_train_summary.csv','train_summary_all.csv','test_integrity.json','manifests/train_vowels.csv','manifests/train_words.csv','manifests/reference_audio.csv','manifests/word_labels.csv','logs/word_smoke_results.json','logs/hmm_patched_results.json','README.md']
for n in required:check('exists '+n,(P/n).is_file() and (P/n).stat().st_size>0)
for p in (P/'scripts').glob('*.py'):ast.parse(p.read_text());check('syntax '+p.name,True)
v=rows('manifests/train_vowels.csv');w=rows('manifests/train_words.csv');t=rows('manifests/test_vowels_integrity.csv');ref=rows('manifests/reference_audio.csv')
for name,rr,expected in [('vowel',v,140),('words',w,1040),('test_integrity',t,70),('reference',ref,251)]:
 check(name+' file count',len(rr)==expected)
 check(name+' decode',all(r['decode_status']=='PASS' for r in rr))
 check(name+' unique id',len(set(r['file_id'] for r in rr))==len(rr))
 for r in rr:check('hash '+r['file_id'],hashlib.sha256(Path(r['relative_path']).read_bytes()).hexdigest()==r['sha256'])
check('test has no signal metrics',all(not r[k] for r in t for k in ['peak','rms','clipping_ratio','dc_offset','silence_ratio_est']))
for name,rr in [('vowel',v),('words',w)]:
 folds=rows('manifests/proposed_'+('vowel' if name=='vowel' else 'word')+'_folds.csv');check(name+' folds cover once',len(folds)==len(rr) and {r['file_id'] for r in folds}=={r['file_id'] for r in rr});speakerfold={}
 for r in folds:speakerfold.setdefault(r['speaker_id'],set()).add(r['validation_fold'])
 check(name+' groups disjoint',all(len(s)==1 for s in speakerfold.values()))
for n,rr in [('train_summary.csv',v),('word_train_summary.csv',w)]:check(n+' coverage',{r['file_id'] for r in rows(n)}=={r['file_id'] for r in rr})
check('word labels count',len(rows('manifests/word_labels.csv'))==52)
check('source docs unchanged since fingerprint',all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in j('logs/source_fingerprints.json').items()))
status=subprocess.check_output(['git','-C',str(P/'reference_code/upstream_hmm'),'status','--porcelain'],text=True);check('upstream snapshot clean',status=='')
head=subprocess.check_output(['git','-C',str(P/'reference_code/upstream_hmm'),'rev-parse','HEAD'],text=True).strip();check('upstream commit',head=='fa1eee5b41eca1f9bf07f5f6b2c42e3edf99875f')
h=j('logs/hmm_patched_results.json');cm=np.array(h['confusion_matrix']);pred=h['predictions'];check('demo metrics crosscheck',len(pred)==84 and cm.sum()==84 and cm.trace()==83 and sum(x['pred']==x['target'] for x in pred)==83 and h['accuracy']==83/84)
for src in ['logs/reference_results.json','logs/word_smoke_results.json','logs/audit_results.json','logs/word_audit_results.json']:j(src);check('JSON readable '+src,True)
for p in list((P/'reference_code').glob('*smoke*.pkl')):
 d=pickle.loads(p.read_bytes());m=d['model'];check('model normalized '+p.name,np.isclose(m.startprob_.sum(),1) and np.allclose(m.transmat_.sum(1),1) and np.allclose(m.weights_.sum(1),1) and np.isfinite(m.covars_).all() and m.covars_.min()>0)
for p in (P/'figures').glob('*.png'):
 from PIL import Image
 with Image.open(p) as im:im.verify()
 check('PNG valid '+p.name,True)
report=(P/'PHASE_00_REPORT.md').read_text()
for match in re.finditer(r'!?\[[^\]]*\]\(([^)]+)\)',report):
 target=match[1]
 if not target.startswith(('http:','https:','#')):check('report link '+target,(P/target).exists())
# Validate inline delivered path references, with explicitly documented basename shorthand.
known=[q for q in P.rglob('*') if q.is_file() and not any(a in q.parts for a in ['.venv','.mpl','__pycache__','.git'])]
for token in re.findall(r'`([^`\n]+)`',report):
 if ' ' in token or '<' in token or '..' in token or token.startswith('http') or not re.search(r'\.(csv|json|md|npz|py|m|patch|txt|log|png)$',token):continue
 candidates=[Path(token),P/token]
 exists=any(q.exists() for q in candidates) or any(q.name==token for q in known)
 if '*' in token:exists=bool(list(P.glob(token)))
 check('inline path '+token,exists)
check('status required keys',all(k in j('phase00_status.json') for k in ['dataset_status','reference_run_status','blockers','recommended_next_actions']))
check('status metric counts',j('phase00_status.json')['dataset_status']['words_train']['files']==len(w) and j('phase00_status.json')['dataset_status']['vowels_train']['files']==len(v))
check('audit totals match CSV',sum(int(r['frames_trimmed']) for r in rows('train_summary.csv'))==j('logs/audit_results.json')['total_frames_trimmed'] and sum(int(r['frames_trimmed']) for r in rows('word_train_summary.csv'))==j('logs/word_audit_results.json')['total_frames_trimmed'])
result=dict(status='PASS',checks_count=len(checks),failed=0,notes='Expected historical FAIL logs retained; no model retraining or official test scoring in verifier.',checks=checks)
(P/'logs/artifact_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
# Exclude binaries/source snapshots/data/venv: separately hashed by manifests/download logs.
index=[]
for p in P.rglob('*'):
 if not p.is_file() or any(part in p.parts for part in ['.venv','.mpl','__pycache__','downloads','upstream_hmm','source_extracts','models_train']):continue
 if p.name in ['artifact_index.json','artifact_verification.json','artifact_verification.log'] or p.suffix=='.pkl':continue
 index.append(dict(path=str(p.relative_to(P)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(P/'artifact_index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='checks'},ensure_ascii=False,indent=2))
