"""Explicit reproduction of a locked method, training inputs only, fresh output required."""
from pathlib import Path
import argparse,pickle,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from xltn.presentation.runtime import *

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--method',required=True);parser.add_argument('--fold',type=int,choices=range(5));parser.add_argument('--output',required=True);args=parser.parse_args()
    output=Path(args.output)
    if output.exists():raise ValueError('Không ghi đè checkpoint; chọn output mới')
    reg=registry();entry=reg['methods'][args.method];rows=dataset();folds=load_folds(ROOT/reg['folds'],rows)
    slot=entry['folds'][str(args.fold)] if args.fold is not None else entry['all_train'];rr=[r for r in rows if args.fold is None or folds[r['file_id']]!=args.fold]
    # Every data path comes from the immutable train-only manifest, never test.
    arrays=[frontend.features(load_audio(ROOT/r['relative_path'])[0],dict(entry['config'],frontend_spec=slot['detector_spec']),dsp())[0] for r in rr]
    model=frontend.fit(rr,arrays,entry['config']);model['reproduction']=dict(method=args.method,fold=args.fold,detector_spec=slot['detector_spec'],train_manifest_sha256=reg['manifest_sha256'])
    output.parent.mkdir(parents=True,exist_ok=True);output.write_bytes(pickle.dumps(model));print('Đã fit đúng method đã khóa; output mới:',output)

if __name__=='__main__':main()
