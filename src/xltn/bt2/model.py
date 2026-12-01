"""MFCC mean/KMeans matching, preserved Phase02–03 numerical conventions."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
LABELS=["a","e","i","o","u"]
def fit_model(rows,arrays,c):
 scaler=StandardScaler().fit(np.vstack(arrays)) if c.get('standardize') else None
 aa=[scaler.transform(a) if scaler else a for a in arrays];centers=[];diagnostics=[]
 for lab in LABELS:
  ids=[i for i,r in enumerate(rows) if r['label_id']==lab];a=np.vstack([aa[i] for i in ids]);k=c.get('k',1)
  if k==1:
   speakers=sorted({rows[i]['speaker_id'] for i in ids});mu=np.mean([np.mean([aa[i].mean(0) for i in ids if rows[i]['speaker_id']==s],axis=0) for s in speakers],axis=0)[None,:];assign=np.zeros(len(a),int);inertia=float(((a-mu)**2).sum())
  else:
   totals={s:sum(len(aa[i]) for i in ids if rows[i]['speaker_id']==s) for s in {rows[i]['speaker_id'] for i in ids}}
   weights=np.concatenate([np.full(len(aa[i]),1/totals[rows[i]['speaker_id']]) for i in ids]) if c.get('balanced') else None
   km=KMeans(n_clusters=k,n_init=10,max_iter=300,random_state=42).fit(a,sample_weight=weights);mu=km.cluster_centers_;assign=km.labels_;inertia=float(km.inertia_)
  centers.append(mu);offset=0
  for i in ids:
   counts=np.bincount(assign[offset:offset+len(aa[i])],minlength=k);offset+=len(aa[i]);diagnostics.append(dict(label=lab,speaker=rows[i]['speaker_id'],file_id=rows[i]['file_id'],counts=counts.tolist(),frames=len(aa[i]),inertia=inertia))
 return dict(config=c,centers=np.array(centers),scaler=scaler,labels=LABELS,diagnostics=diagnostics,train_ids=[r['file_id'] for r in rows],scaler_fit_ids=[r['file_id'] for r in rows] if scaler else [])

def scores(model,a):
 if model['scaler'] is not None:a=model['scaler'].transform(a)
 mu=model['centers']
 if model['config'].get('framewise'):return -np.mean(np.min(np.sum((a[:,None,None,:]-mu[None,:,:,:])**2,axis=-1),axis=2),axis=0)
 return -np.min(np.sqrt(np.sum((a.mean(0)[None,None,:]-mu)**2,axis=-1)),axis=1)
