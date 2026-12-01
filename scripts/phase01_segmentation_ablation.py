"""One paired D1-vs-existing-D0 validation pilot; no sweep or full CV grid."""
from pathlib import Path
import time,pickle,collections,copy
import numpy as np
from sklearn.preprocessing import StandardScaler
from xltn.artifacts import *
from xltn.data import read_manifest,load_folds,fold_records
from xltn.acoustic import fit_gmmhmm
from xltn.evaluation import prediction,export_evaluation
from xltn.visualization import confusion_figure,save
import matplotlib.pyplot as plt

def main():
 root=Path.cwd();run=root/'experiments/phase01/phase01_v2';basecfg=read_json(run/'resolved_config.json');cfg=copy.deepcopy(basecfg);cfg['hmm_pilot']['detector']='D1';cache=read_csv(run/'cache_manifest.csv');fold=cfg['hmm_pilot']['fold'];all_summary=[]
 for data,dim in [('vowels',13),('words',39)]:
  out=run/'contributions'/f'D1_validation_{data}_D{dim}_S3_M1_fold{fold}';out.mkdir(parents=True,exist_ok=True);signature=digest({'source':source_hash(),'config':cfg,'manifest':read_json(run/'provenance.json')['manifests'][data],'fold':fold,'D':dim})
  if (out/'summary.json').exists():
   old=read_json(out/'summary.json')
   if old['signature']!=signature:raise ValueError('Ablation checkpoint signature conflict')
   all_summary.append(old);continue
  rows=read_manifest(root/f'preflight/manifests/train_{data}.csv',root,verify_hash=False);folds=load_folds(root/f"preflight/manifests/proposed_{'vowel' if data=='vowels' else 'word'}_folds.csv",rows);train,val=fold_records(rows,folds,fold);labels=sorted(set(r['label_id'] for r in rows));features={}
  namespace='vowel_provisional' if data=='vowels' else 'words_train'
  for r in cache:
   if r['method']=='D1' and namespace in r['path']:
    with np.load(root/r['path'],allow_pickle=False) as f:features[r['file_id']]=f['mfcc39']
  scaler=StandardScaler().fit(np.vstack([features[r['file_id']] for r in train]));scaled={r['file_id']:scaler.transform(features[r['file_id']])[:,:dim] for r in rows};models={};health=[];tick=time.perf_counter()
  for label in labels:
   group=[r for r in train if r['label_id']==label];attempts=[]
   for attempt in range(2):
    try:
     model,result=fit_gmmhmm([scaled[r['file_id']] for r in group],3,1,cfg['hmm_pilot'],1 if attempt==0 else 10);result['attempt']=attempt;attempts.append(result)
     if result['status']=='PASS':models[label]=model;break
    except Exception as exc:attempts.append({'status':'FAIL','error':str(exc),'attempt':attempt})
   health.append(dict(label_id=label,status=attempts[-1]['status'],attempts=attempts,training_ids=[r['file_id'] for r in group]))
  train_seconds=time.perf_counter()-tick;pred=[];tick=time.perf_counter()
  for row in val:
   if len(models)!=len(labels):pred.append(prediction(row,[],labels,fold,out.name,'incomplete class set'))
   else:
    try:pred.append(prediction(row,[models[l].score(scaled[row['file_id']])/len(scaled[row['file_id']]) for l in labels],labels,fold,out.name))
    except Exception as exc:pred.append(prediction(row,[],labels,fold,out.name,str(exc)))
  infer=time.perf_counter()-tick;metric=export_evaluation(out,pred,labels);confusion_figure(out/'confusion',metric);write_json(out/'model_health.json',health);write_json(out/'resolved_config.json',cfg)
  bundle=dict(models=models,scaler=scaler,config=cfg,dimension=dim,label_order=labels,training_ids=[r['file_id'] for r in train]);(out/'bundle.pkl').write_bytes(pickle.dumps(bundle));reload=pickle.loads((out/'bundle.pkl').read_bytes());err=0.
  if len(models)==len(labels):
   sample=scaled[val[0]['file_id']];err=max(abs(models[l].score(sample)-reload['models'][l].score(sample)) for l in labels)
  # Baseline reused exactly, not refit. Pair by file_id; retain gained/lost/failed cases.
  baseline=run/'pilot'/f'{namespace}_D{dim}_S3_M1_fold{fold}';basepred={r['file_id']:r for r in read_csv(baseline/'predictions.csv')};pairs=[]
  for row in pred:
   before=basepred[row['file_id']];b=before['pred_label_id']==before['true_label_id'] and before['status']=='PASS';a=row['pred_label_id']==row['true_label_id'] and row['status']=='PASS';pairs.append(dict(file_id=row['file_id'],speaker_id=row['speaker_id'],true_label_id=row['true_label_id'],D0_pred=before['pred_label_id'],D1_pred=row['pred_label_id'],D0_correct=b,D1_correct=a,delta_correct=int(a)-int(b),fold_id=fold))
  write_csv(out/'paired_predictions.csv',pairs);base=read_json(baseline/'summary.json');summary=dict(status='PASS' if len(models)==len(labels) and metric['failure_count']==0 else 'FAIL',signature=signature,dataset=data,fold_id=fold,dimension=dim,states=3,mixtures=1,n_validation=len(pred),valid_models=len(models),train_ids=[r['file_id'] for r in train],validation_ids=[r['file_id'] for r in val],scaler_fit_ids=[r['file_id'] for r in train],scaler_mean=scaler.mean_.tolist(),scaler_variance=scaler.var_.tolist(),baseline_artifact=str(baseline.relative_to(root)),baseline_accuracy=base['metrics']['accuracy'],proposed_accuracy=metric['accuracy'],delta_accuracy_pp=100*(metric['accuracy']-base['metrics']['accuracy']),gained=sum(p['delta_correct']==1 for p in pairs),lost=sum(p['delta_correct']==-1 for p in pairs),unchanged=sum(p['delta_correct']==0 for p in pairs),training_seconds=train_seconds,inference_seconds=infer,fit_only_total_seconds=sum(a.get('fit_seconds',0) for h in health for a in h['attempts']),roundtrip_max_abs_score_error=err,config=cfg,caveat='single prespecified fold; no five-fold winner or generalization claim; only segmentation changes plus refit dependent features/scaler/models')
  write_json(out/'summary.json',summary);all_summary.append(summary);print(data,summary['baseline_accuracy'],summary['proposed_accuracy'],'gained/lost',summary['gained'],summary['lost'],flush=True)
 write_json(run/'contributions/D1_validation_summary.json',all_summary)
 fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
 for ax,r in zip(axs,all_summary):
  ax.bar(['D0','D1'],[r['baseline_accuracy']*100,r['proposed_accuracy']*100],color=['C0','C1']);ax.set_ylim(0,100);ax.set_ylabel('Fold-0 validation accuracy (%)');ax.set_title(r['dataset']+f" (n={r['n_validation']})")
 save(fig,run/'contributions/C01_D1_validation_before_after')
if __name__=='__main__':main()
