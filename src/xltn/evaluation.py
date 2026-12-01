"""Utterance metrics with explicit technical failures and unknown truth."""
import numpy as np
from sklearn.metrics import f1_score
from .artifacts import write_csv,write_json

PREDICTION_FIELDS='file_id speaker_id true_label_id pred_label_id correct score_top1 score_top2 margin fold_id run_id status error'.split()
def prediction(row,scores,labels,fold_id,run_id,error=''):
 out=dict.fromkeys(PREDICTION_FIELDS,'');out.update(file_id=row['file_id'],speaker_id=row.get('speaker_id','UNKNOWN'),true_label_id=row.get('label_id',''),fold_id=fold_id,run_id=run_id,status='FAIL' if error else 'PASS',error=error)
 if error:
  if out['true_label_id']:out['correct']=False
  return out
 scores=np.asarray(scores,dtype=float)
 if len(scores)!=len(labels) or not np.isfinite(scores).all():return prediction(row,[],labels,fold_id,run_id,'nonfinite/incomplete score vector')
 order=np.argsort(-scores,kind='stable');top=order[0];second=order[1] if len(order)>1 else top;out.update(pred_label_id=labels[top],score_top1=float(scores[top]),score_top2=float(scores[second]),margin=float(scores[top]-scores[second]))
 if out['true_label_id']:out['correct']=out['true_label_id']==out['pred_label_id']
 return out

def metrics(records,labels):
 if len({r['file_id'] for r in records})!=len(records):raise ValueError('Duplicate utterances in evaluation')
 known=[r for r in records if r['true_label_id']];unknown=len(records)-len(known);matrix=np.zeros((len(labels),len(labels)+1),dtype=int);truth=[];pred=[]
 for r in known:
  if r['true_label_id'] not in labels:raise ValueError('Unknown truth label')
  p=r['pred_label_id'] if r['status']=='PASS' and r['pred_label_id'] in labels else 'FAIL';matrix[labels.index(r['true_label_id']),labels.index(p) if p in labels else len(labels)]+=1;truth.append(r['true_label_id']);pred.append(p)
 failures=sum(r['status']!='PASS' for r in records);acc=float(sum(a==b for a,b in zip(truth,pred))/len(known)) if known else None
 return dict(n_samples=len(records),n_labeled=len(known),n_unknown_truth=unknown,accuracy=acc,metric_scope='all labeled utterances; technical failures in denominator' if known else 'NO_KNOWN_TRUTH',macro_f1=float(f1_score(truth,pred,labels=labels,average='macro',zero_division=0)) if known else None,failure_count=failures,failure_rate=failures/len(records) if records else 0,per_class_recall={l:float(matrix[i,i]/matrix[i].sum()) if matrix[i].sum() else None for i,l in enumerate(labels)},confusion_counts=matrix.tolist(),confusion_rows=labels,confusion_columns=labels+['FAIL'])

def aggregate_folds(records,labels):
 pooled=metrics(records,labels);fold_metrics={str(k):metrics([r for r in records if str(r['fold_id'])==str(k)],labels) for k in sorted(set(r['fold_id'] for r in records),key=str)};acc=[v['accuracy'] for v in fold_metrics.values() if v['accuracy'] is not None];pooled.update(fold_metrics=fold_metrics,fold_accuracy_mean=float(np.mean(acc)) if acc else None,fold_accuracy_sample_sd=float(np.std(acc,ddof=1)) if len(acc)>1 else None);return pooled

def ranking_key(summary):
 return (summary['accuracy'] if summary['accuracy'] is not None else -1,-summary['failure_rate'],summary['macro_f1'] if summary['macro_f1'] is not None else -1,-summary['parameter_count'],-summary['runtime_s'])

def export_evaluation(out,records,labels):
 from pathlib import Path
 out=Path(out);m=aggregate_folds(records,labels);write_csv(out/'predictions.csv',records,PREDICTION_FIELDS);write_json(out/'metrics.json',m)
 write_csv(out/'confusion_counts.csv',[dict(true_label_id=l,**{c:v for c,v in zip(m['confusion_columns'],row)}) for l,row in zip(labels,m['confusion_counts'])]);return m
