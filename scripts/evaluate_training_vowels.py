"""Cache descriptive resubstitution results of the unchanged all-training checkpoints; never fit."""
from pathlib import Path
from xltn.presentation.runtime import *
from xltn.presentation.overview import TRAIN_RESULTS,task_methods
from xltn.artifacts import write_csv
from xltn.evaluation import export_evaluation

def main():
    c=load_config();reg=registry(c);rows=dataset(c);audio={r['file_id']:load_audio(ROOT/r['relative_path'])[0] for r in rows}
    for name in task_methods('bt1')+task_methods('bt2'):
        e=reg['methods'][name];folder=TRAIN_RESULTS/name
        guard=dict(checkpoint_sha256=e['all_train']['sha256'],manifest_sha256=reg['manifest_sha256'],frontend_spec=e['all_train']['detector_spec'],dsp_sha256=reg['dsp_sha256'])
        if (folder/'metrics.json').exists():
            assert read_json(folder/'evaluation_guard.json')==guard;continue
        model,meta=load_model(c,name,all_train=True);pred=[]
        for row in rows:
            a,_=feature(audio[row['file_id']],model,meta,c)
            pred.append(prediction(row,frontend.scores(model,a),LABELS,'training_resubstitution',name))
        metrics=export_evaluation(folder,pred,LABELS);write_json(folder/'evaluation_guard.json',guard)
        write_json(folder/'scope.json',dict(scope='training resubstitution; evaluation on the same140 files used for fitting',new_fits=0,independent_validation=False,test_audio_read=False))
        print(name,round(metrics['accuracy']*len(rows)),'/',len(rows),flush=True)

if __name__=='__main__':main()
