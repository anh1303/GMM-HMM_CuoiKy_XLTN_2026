"""Explicit authorized evaluation; fixed models/specs, no training or test-time tuning."""
from pathlib import Path
import argparse,pickle,time
import numpy as np
from xltn.artifacts import *
from xltn.data import load_audio
from xltn.evaluation import prediction,export_evaluation
from xltn.vowels import frontend

ROOT=Path.cwd();OUT=Path('experiments/bt1_bt2/final');TEST=Path('Data/Dataset_vowels/NguyenAmKiemThu-16k');TRAIN=Path('Data/Dataset_vowels/NguyenAmHuanLuyen-16k')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--authorized-official',action='store_true');p.add_argument('--split-confirmed',action='store_true');p.add_argument('--rerun',action='store_true');a=p.parse_args()
    if not(a.authorized_official and a.split_confirmed):raise ValueError('Official evaluation requires explicit authorization and split confirmation before audio I/O')
    reg=read_json('configs/vowels/delivery_registry.json');dsp=read_json(reg['dsp']);train=read_csv(reg['manifest']);train_files=sorted(TRAIN.rglob('*.wav'));test_files=sorted(TEST.rglob('*.wav'))
    assert {str(x) for x in train_files}=={r['relative_path'] for r in train},'Training folder differs from locked manifest'
    speakers_train={x.parent.name for x in train_files};speakers_test={x.parent.name for x in test_files};assert not speakers_train&speakers_test
    train_hashes={r['sha256'] for r in train};rows=[]
    for i,path in enumerate(test_files):
        label=path.stem.lower();assert label in reg['labels'];h=sha256(path);assert h not in train_hashes
        x,sr,_=load_audio(path);rows.append(dict(file_id=f'test_{i+1:04d}',relative_path=str(path),speaker_id=path.parent.name,label_id=label,split='official_test',sha256=h,sample_rate=sr,n_samples=len(x)))
    assert len({r['sha256'] for r in rows})==len(rows),'Duplicate test waveforms'
    write_csv(OUT/'test_manifest.csv',rows)
    write_json(OUT/'dataset_split_audit.json',dict(train_files=len(train),train_speakers=len(speakers_train),test_files=len(rows),test_speakers=len(speakers_test),speaker_overlap=[],content_hash_overlap=[],
        assignment_expected=dict(train_files=105,train_speakers=21,test_files=105,test_speakers=21),actual_split_preserved=True,labels_from='filenames inside the user-confirmed labeled test directory',
        train_per_label={l:sum(r['label_id']==l for r in train) for l in reg['labels']},test_per_label={l:sum(r['label_id']==l for r in rows) for l in reg['labels']}))
    audio={r['file_id']:load_audio(r['relative_path'])[0] for r in rows};summaries=[]
    for method,entry in reg['methods'].items():
        slot=entry['all_train'];assert sha256(slot['path'])==slot['sha256'];m=pickle.loads(Path(slot['path']).read_bytes());assert set(m['train_ids'])=={r['file_id'] for r in train}
        if m['scaler_fit_ids']:assert set(m['scaler_fit_ids'])==set(m['train_ids'])
        folder=OUT/'official'/method;guard=dict(model_sha256=slot['sha256'],test_manifest_sha256=sha256(OUT/'test_manifest.csv'),dsp_sha256=sha256(reg['dsp']),frontend_spec=slot['detector_spec'],config=entry['config'])
        if (folder/'evaluation_guard.json').exists() and read_json(folder/'evaluation_guard.json')!=guard:raise ValueError('Official result compatibility changed; do not overwrite prior evidence')
        if not(folder/'metrics.json').exists() or a.rerun:
            records=[];native=[];diags=[];t=time.perf_counter()
            for row in rows:
                features,diag=frontend.features(audio[row['file_id']],dict(entry['config'],frontend_spec=slot['detector_spec']),dsp);scores=frontend.scores(m,features)
                records.append(prediction(row,scores,reg['labels'],'official',method));native.append(dict(file_id=row['file_id'],**dict(zip(reg['labels'],map(float,scores)))));diags.append(dict(file_id=row['file_id'],**diag))
            metrics=export_evaluation(folder,records,reg['labels']);write_csv(folder/'native_scores.csv',native);write_csv(folder/'diagnostics.csv',diags);write_json(folder/'evaluation_guard.json',guard);write_json(folder/'timing.json',dict(seconds=time.perf_counter()-t,new_fits=0,scaler_fit_on_test=False))
        else:metrics=read_json(folder/'metrics.json')
        entry['official_predictions']=str(folder/'predictions.csv');entry['official_metrics']=str(folder/'metrics.json')
        summaries.append(dict(method=method,**metrics));print(method,round(metrics['accuracy']*len(rows)), '/',len(rows),flush=True)
    reg.update(official_authorized=True,official_root=str(TEST),test_manifest=str(OUT/'test_manifest.csv'),test_manifest_sha256=sha256(OUT/'test_manifest.csv'),official_test='EVALUATED_FIXED_METHODS_NO_TUNING')
    write_json('configs/vowels/delivery_registry.json',reg);write_json(OUT/'official_summary.json',summaries)
    defaults=read_json('configs/vowels/run_defaults.json');defaults['result_set']='official';write_json('configs/vowels/run_defaults.json',defaults)

if __name__=='__main__':main()
