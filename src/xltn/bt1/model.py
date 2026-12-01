"""FFT speaker-balanced templates; full-vector Euclidean classification."""
import numpy as np
LABELS=['a','e','i','o','u']
def fit_model(rows,arrays,c):
 centers=[];diagnostics=[]
 for lab in LABELS:
  ids=[i for i,r in enumerate(rows) if r['label_id']==lab]
  speakers=sorted({rows[i]['speaker_id'] for i in ids})
  mu=np.mean([np.mean([arrays[i].mean(0) for i in ids if rows[i]['speaker_id']==s],axis=0) for s in speakers],axis=0)[None,:]
  centers.append(mu)
  for i in ids:diagnostics.append(dict(label=lab,speaker=rows[i]['speaker_id'],file_id=rows[i]['file_id'],frames=len(arrays[i])))
 return dict(config=c,centers=np.array(centers),scaler=None,labels=LABELS,diagnostics=diagnostics,train_ids=[r['file_id'] for r in rows],scaler_fit_ids=[])
def scores(model,a):
 return -np.sqrt(np.sum((a.mean(0)[None,None,:]-model['centers'])**2,axis=-1))[:,0]
