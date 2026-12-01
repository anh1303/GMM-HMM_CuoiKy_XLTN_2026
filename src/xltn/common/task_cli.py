"""Task-neutral CLI. No imports of HMM code; task module selected explicitly."""
from pathlib import Path
import argparse,importlib,pickle,time
from . import *
from .vowel_features import features
LABELS=['a','e','i','o','u']
def main(task):
 family={'bt1':'fft','bt2':'mfcc'}[task];backend=importlib.import_module(f'xltn.{task}.model')
 p=argparse.ArgumentParser(prog=f'python -m xltn.{task}.cli');sub=p.add_subparsers(dest='command',required=True)
 for cmd in ['fit','cv']:
  q=sub.add_parser(cmd);q.add_argument('--config',required=True);q.add_argument('--output',required=True)
 q=sub.add_parser('predict');q.add_argument('--model',required=True);q.add_argument('--manifest',required=True);q.add_argument('--output',required=True);q.add_argument('--allow-official-test',action='store_true')
 q=sub.add_parser('evaluate');q.add_argument('--predictions',required=True);q.add_argument('--output',required=True)
 q=sub.add_parser('baseline-status');q.add_argument('--index',default=f'experiments/{task}/historical_runs.json')
 a=p.parse_args();root=Path.cwd();dsp=read_json('configs/dsp_baseline.json')
 if a.command=='baseline-status':
  import json
  index=read_json(a.index)
  for r in index['baselines']:
   assert sha256(r['summary'])==r['summary_sha256'],'Historical summary changed'
  print(json.dumps(index,indent=2));return
 if a.command=='evaluate':export_evaluation(a.output,read_csv(a.predictions),LABELS);return
 if a.command=='predict':
  rows=read_csv(a.manifest)
  if any(r.get('split') not in ('train','validation') for r in rows) and not a.allow_official_test:raise ValueError('Official/non-development data require explicit authorization flag')
  model=pickle.loads(Path(a.model).read_bytes());c=model['config']
  if c['family']!=family:raise ValueError('Model belongs to another task')
  out=[]
  for r in rows:
   try:out.append(prediction(r,backend.scores(model,features(load_audio(root/r['relative_path'])[0],c,dsp)),LABELS,-1,task))
   except Exception as exc:out.append(prediction(r,[],LABELS,-1,task,str(exc)))
  export_evaluation(a.output,out,LABELS);return
 c=read_json(a.config)
 if c['family']!=family:raise ValueError('Config belongs to another task')
 if family=='fft' and (c.get('k',1)!=1 or c.get('standardize') or c.get('framewise')):raise ValueError('Unsupported FFT config')
 out=Path(a.output).resolve()
 # New outputs must remain in the task namespace; history is read-only.
 if not any(out.is_relative_to((root/base/task).resolve()) for base in ['experiments','models']):raise ValueError('Output must be under experiments/<task> or models/<task>')
 if out.exists():raise ValueError('Use a fresh output path; never overwrite a historical checkpoint')
 rows=read_manifest('preflight/manifests/train_vowels.csv',root);arrays=[features(load_audio(root/r['relative_path'])[0],c,dsp) for r in rows]
 provenance=dict(scope='provisional train only',manifest_sha256=sha256('preflight/manifests/train_vowels.csv'),fold_sha256=sha256('preflight/manifests/proposed_vowel_folds.csv'),config=c,dsp=dsp,official_test_audio_reads=0,module_sha256=sha256(backend.__file__),code_sha256={str(p.relative_to(root)):sha256(p) for p in sorted((root/'src/xltn').rglob('*.py'))})
 if a.command=='fit':
  model=backend.fit_model(rows,arrays,c);model['provenance']=provenance;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(pickle.dumps(model));return
 out.mkdir(parents=True);folds=load_folds('preflight/manifests/proposed_vowel_folds.csv',rows);pred=[];started=time.perf_counter()
 for fold in range(5):
  tr=[i for i,r in enumerate(rows) if folds[r['file_id']]!=fold];va=[i for i,r in enumerate(rows) if folds[r['file_id']]==fold]
  model=backend.fit_model([rows[i] for i in tr],[arrays[i] for i in tr],c);model.update(provenance=provenance,fold=fold);(out/f'fold{fold}.pkl').write_bytes(pickle.dumps(model))
  for i in va:pred.append(prediction(rows[i],backend.scores(model,arrays[i]),LABELS,fold,task))
 export_evaluation(out,pred,LABELS);write_json(out/'provenance.json',dict(**provenance,runtime_seconds=time.perf_counter()-started))
