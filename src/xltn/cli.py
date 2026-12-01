"""Only implemented Phase01 operations are exposed; no official-test or full-grid command."""
import argparse
from pathlib import Path
from .artifacts import read_json
from .data import read_manifest,load_folds
from .evaluation import export_evaluation

def main():
 p=argparse.ArgumentParser(prog='xltn');sub=p.add_subparsers(dest='command',required=True)
 run=sub.add_parser('phase01',help='Train-only DSP, segmentation, review and optional one-fold HMM pilot');run.add_argument('--config',default='configs/dsp_baseline.json');run.add_argument('--run-id',default='phase01_v1');run.add_argument('--skip-pilot',action='store_true')
 check=sub.add_parser('validate',help='Check train manifest/group folds without rerunning data audit');check.add_argument('--dataset',choices=['vowels','words'],required=True)
 ev=sub.add_parser('evaluate',help='Evaluate logged predictions; does not train or read audio');ev.add_argument('--predictions',required=True);ev.add_argument('--labels',nargs='+',required=True);ev.add_argument('--output',required=True)
 args=p.parse_args();root=Path.cwd()
 if args.command=='phase01':
  import runpy,sys
  sys.argv=[str(root/'scripts/run_phase01.py'),'--config',args.config,'--run-id',args.run_id]+(['--skip-pilot'] if args.skip_pilot else []);runpy.run_path(str(root/'scripts/run_phase01.py'),run_name='__main__')
 elif args.command=='validate':
  d='vowels' if args.dataset=='vowels' else 'words';rows=read_manifest(root/f'preflight/manifests/train_{d}.csv',root);fold=load_folds(root/f"preflight/manifests/proposed_{'vowel' if d=='vowels' else 'word'}_folds.csv",rows);print({'status':'PASS','files':len(rows),'folds':len(set(fold.values()))})
 else:
  import csv,json
  rows=list(csv.DictReader(Path(args.predictions).open()));print(json.dumps(export_evaluation(args.output,rows,args.labels),indent=2))
if __name__=='__main__':main()
