"""Acceptance only: no fitting, threshold tuning, data audit or official-test audio reads."""
from pathlib import Path
import ast,re,csv,json,hashlib,collections,copy
import numpy as np
from xltn.artifacts import *
from xltn.data import load_folds,fold_records
from xltn.features import FeatureCache
from xltn.evaluation import aggregate_folds
from PIL import Image

ROOT=Path.cwd();RUN=ROOT/'experiments/phase01/phase01_v2';checks=[]
def check(name,ok,detail=''):
 checks.append(dict(name=name,status='PASS' if ok else 'FAIL',detail=detail))
 if not ok:raise AssertionError(name+': '+str(detail))

def main():
 REPORTS=ROOT/'reports/phase01';write_json(REPORTS/'phase01_acceptance.json',{'status':'RUNNING','note':'Final acceptance checks in progress'})
 for path in list((ROOT/'src').rglob('*.py'))+list((ROOT/'scripts').glob('*.py'))+list((ROOT/'tests').glob('*.py')):ast.parse(path.read_text());check('syntax '+str(path.relative_to(ROOT)),True)
 cfg=read_json(RUN/'resolved_config.json');prov=read_json(RUN/'provenance.json');check('source hash unchanged',source_hash()==prov['code_content_sha256']);check('runner hash unchanged',sha256(ROOT/'scripts/run_phase01.py')==prov['runner_sha256']);check('config hash',digest(cfg)==prov['config_sha256']);check('tests passed','Ran 9 tests' in (REPORTS/'phase01_tests.log').read_text() and '\nOK' in (REPORTS/'phase01_tests.log').read_text())
 raw=read_csv(RUN/'segmentation_results.csv');cache=read_csv(RUN/'cache_manifest.csv');lookup={(r['dataset'],r['file_id'],r['detector'],r['region']):r for r in raw};check('unique segmentation keys',len(lookup)==len(raw));check('2920 result rows',len(raw)==2920);check('2360 cache records',len(cache)==2360)
 records={}
 for dataset,expected in [('vowels',140),('words',1040)]:
  rows=read_csv(ROOT/f'preflight/manifests/train_{dataset}.csv');records[dataset]=rows;check(dataset+' manifest count',len(rows)==expected);ids={r['file_id'] for r in rows}
  check(dataset+' exact feature coverage',ids=={r['file_id'] for r in raw if r['dataset']==dataset})
  for r in rows:check('raw hash '+r['file_id'],sha256(ROOT/r['relative_path'])==r['sha256'])
  path=ROOT/f"preflight/manifests/proposed_{'vowel' if dataset=='vowels' else 'word'}_folds.csv";folds=load_folds(path,rows);check(dataset+' fold hash',sha256(path)==prov['split_hashes'][dataset])
  for fold in range(5):
   train,val=fold_records(rows,folds,fold);check(dataset+f' disjoint fold{fold}',not(set(r['speaker_id'] for r in train)&set(r['speaker_id'] for r in val)));check(dataset+f' all train labels fold{fold}',set(r['label_id'] for r in train)==set(r['label_id'] for r in rows))
 for r in raw:
  check('valid crop '+r['file_id']+r['detector']+r['region'],0<=int(r['crop_start_sample'])<int(r['crop_end_sample'])<=int(r['n_samples']) and int(r['frames'])>0 and r['status']=='PASS')
  if r['dataset']=='words':check('word full only '+r['file_id'],r['region']=='full')
  if r['region']=='D2':check('same middle frames '+r['file_id']+r['detector'],r['frames']==lookup[('vowels',r['file_id'],r['detector'],'middle')]['frames'])
 # Cheap complete metadata/finite/cache digest validation, no re-extraction.
 for r in cache:
  path=ROOT/r['path'];check('cache file '+r['key'],path.is_file())
  with np.load(path,allow_pickle=False) as z:
   a=z['mfcc39'];starts=z['frame_starts'];check('cache shape finite '+r['key'],a.shape==(int(r['frames']),39) and np.isfinite(a).all() and len(starts)==len(a) and (len(starts)==1 or np.all(np.diff(starts)==160)))
 # D0 compatibility checked across all train using stored Phase00 boundaries; no signal re-audit.
 for dataset,summary in [('vowels','train_summary.csv'),('words','word_train_summary.csv')]:
  old={r['file_id']:r for r in read_csv(ROOT/'preflight'/summary)}
  for fid,o in old.items():
   new=lookup[(dataset,fid,'D0','full')];check('D0 span parity '+fid,abs(float(new['span_s'])-float(o['speech_span_s']))<=1/16000+1e-9)
 before=read_json(RUN/'protected_phase00_before.json');check('Phase00 snapshot hash',all((ROOT/p).is_file() and sha256(ROOT/p)==h for p,h in before.items()))
 current={str(p.relative_to(ROOT)) for p in (ROOT/'preflight').rglob('*') if p.is_file() and not any(a in p.parts for a in ['.venv','.mpl','__pycache__','.git'])};check('Phase00 no extra files',current==set(before))
 review=read_csv(RUN/'review/review_annotations.csv');check('review56',len(review)==56);check('human annotation remains blank',all(not r[k] for r in review for k in ['manual_speech_start_s','manual_speech_end_s','manual_label_verified','reviewer','reviewed_at']));check('clipping retained',any(r['file_id']=='train_word_0691' and r['clipping_flag']=='True' for r in review))
 # Ground truth/annotation template is never fed back to detector selection in this phase.
 all_health=read_json(RUN/'pilot_model_health.json');summaries=read_json(RUN/'pilot_summary.json');check('pilot114 class contexts',len(all_health)==114);check('stress5 failed classes',len([r for r in all_health if r['status']=='FAIL'])==5)
 for summary in summaries:
  folder=RUN/'pilot'/summary['config_id'];labels=sorted(set(r['label_id'] for r in records[summary['dataset']]));pred=read_csv(folder/'predictions.csv');met=aggregate_folds(pred,labels);check('pilot metrics '+summary['config_id'],met['accuracy']==summary['metrics']['accuracy'] and met['failure_count']==summary['metrics']['failure_count']);check('pilot validation coverage '+summary['config_id'],set(r['file_id'] for r in pred)==set(summary['validation_file_ids']));check('scaler fold train only '+summary['config_id'],set(summary['scaler_fit_ids'])==set(summary['train_file_ids']) and not set(summary['train_file_ids'])&set(summary['validation_file_ids']))
  if summary['status']=='FAIL':check('incomplete model set explicit failure',summary['valid_models']<summary['classes'] and met['failure_count']==len(pred))
  check('pilot serialization '+summary['config_id'],summary['roundtrip_max_abs_score_error']<=1e-8)
 for row in all_health:
  check('max one retry '+row['config_id']+row['label_id'],len(row['attempts'])<=2)
  for trial in row['attempts']:
   if 'history' not in trial:continue
   history=trial['history'];check('aligned history '+row['config_id']+row['label_id']+str(trial['attempt']),[h['em_updates'] for h in history]==list(range(len(history))) and len(history)<=51 and all(h['min_covariance']>=.001 for h in history));check('final LL alignment '+row['label_id'],abs(history[-1]['total_log_likelihood']-trial['final_total_log_likelihood'])<1e-7)
 for summary in read_json(RUN/'contributions/D1_validation_summary.json'):
  data=summary['dataset'];dim=summary['dimension'];folder=RUN/f'contributions/D1_validation_{data}_D{dim}_S3_M1_fold0';pairs=read_csv(folder/'paired_predictions.csv');labels=sorted(set(r['label_id'] for r in records[data]));m=aggregate_folds(read_csv(folder/'predictions.csv'),labels);check('paired validation identity '+data,set(summary['validation_ids'])==set(r['file_id'] for r in pairs));check('paired gains losses '+data,sum(int(r['delta_correct']) for r in pairs)==summary['gained']-summary['lost']);check('D1 metrics '+data,m['accuracy']==summary['proposed_accuracy']);check('D1 scaler train only '+data,not set(summary['scaler_fit_ids'])&set(summary['validation_ids']))
  # Independently recompute fold scaler means from cached D1 arrays; no model refit.
  namespace='vowel_provisional' if data=='vowels' else 'words_train';wanted=set(summary['train_ids']);arrays=[]
  for r in cache:
   if r['method']=='D1' and r['file_id'] in wanted and namespace in r['path']:
    with np.load(ROOT/r['path'],allow_pickle=False) as z:arrays.append(z['mfcc39'])
  check('D1 scaler numeric train mean '+data,np.allclose(np.vstack(arrays).mean(0),summary['scaler_mean'],rtol=1e-12,atol=1e-12))
 check('CLI evaluate readback',read_json(RUN/'evaluation_readback/metrics.json')['accuracy']==summaries[0]['metrics']['accuracy'])
 for p in (REPORTS/'PHASE_01_REPORT.md',ROOT/'reports/CONTRIBUTION_TRACKER.md'):
  for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',p.read_text()):
   if target.startswith(('http:','https:','#')):continue
   check('report link '+target,(p.parent/target).exists())
 figs=list(RUN.rglob('*.png'));check('figures present',len(figs)>=70)
 for p in figs:
  with Image.open(p) as im:im.verify()
  check('PNG '+str(p.relative_to(ROOT)),True)
 for p in RUN.rglob('*.svg'):check('SVG '+p.name,'<svg' in p.read_text()[:1000])
 status=read_json(REPORTS/'phase01_status.json');check('required status fields',all(k in status for k in ['phase','status','dataset_version','split_status','official_test_status','completed','failed','blocked','selected_configs','artifacts','next_actions']));check('no official test reads in contract',read_json(RUN/'data_contract.json')['official_test_audio_reads']==0)
 plan=(ROOT/'plan/MASTER_EXPERIMENT_PLAN.md').read_text();check('Master additions preserved prior sections',all(f'## {i}.' in plan for i in range(16)));check('tracker all7 fields',all(k in (ROOT/'reports/CONTRIBUTION_TRACKER.md').read_text() for k in ['Problem','Root cause','Solution','Before','Ablation','Trade-off','Conclusion']))
 acceptance=dict(status='PASS',checks_count=len(checks),failures=0,tests=9,phase00_files_unchanged=len(before),training_audio_verified=1180,official_test_audio_reads=0,feature_cache_entries=2360,figures_png=len(figs),checks=checks,expected_experiment_failure='word D39/S7/M3 fold0:47/52 valid; entire config FAIL, not hidden',notes='No retraining, no official test scoring, no lab reruns. Phase01 gate covers implemented scope, not model selection or human GT signoff.')
 write_json(REPORTS/'phase01_acceptance.json',acceptance)
 index=[]
 for parent in [ROOT/'src',ROOT/'scripts',ROOT/'tests',ROOT/'configs',ROOT/'reports',RUN]:
  for p in parent.rglob('*'):
   if not p.is_file() or any(a in p.parts for a in ['__pycache__','cache']):continue
   if p.name in ['phase01_acceptance.json','phase01_artifact_index.json','phase01_acceptance.log']:continue
   index.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha256(p)))
 write_json(REPORTS/'phase01_artifact_index.json',index)
 print(json.dumps({k:v for k,v in acceptance.items() if k!='checks'},indent=2))
if __name__=='__main__':main()
