"""Explicit normalization-level controls and bounded FFT multi-prototypes."""
import numpy as np
from sklearn.cluster import KMeans
from xltn.bt1 import advanced as adv,model as template
from xltn.segmentation import segment
from xltn.common.regions import region
from xltn.features import fft_features
LABELS=['a','e','i','o','u']
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
def features(x,c,dsp):
 if c.get('waveform_norm')=='peak':x=x/max(float(abs(x).max()),1e-12)
 elif c.get('waveform_norm')=='rms':x=x/max(float(np.sqrt(np.mean(x*x))),1e-12)
 s,_,_=segment(x,dsp,c.get('detector','D0'));r=region(x,s,c.get('region','middle'),dsp);a,_=fft_features(x[s.start:s.end],dsp,c['nfft'])
 if c.get('log_envelope'):
  log=adv.envelope(a,c['cutoff_ms'])[3];a=unit(log-log.mean(axis=1,keepdims=True))
 else:a=adv.transform(a,c)
 a=a[r['indices']]
 if c.get('utterance_l2'):a=unit(a.mean(0,keepdims=True))
 return a,dict(start=s.start,end=s.end,region_start=r['start'],region_end=r['end'],frames=len(a),detector_fallback=s.fallback,region_fallback=r['fallback'])
def fit_model(rows,arrays,c):
 k=c.get('k',1)
 if k==1:model=template.fit_model(rows,arrays,c)
 else:
  centers=[];diagnostics=[]
  for lab in LABELS:
   ix=[i for i,r in enumerate(rows) if r['label_id']==lab];a=np.vstack([arrays[i] for i in ix]);km=KMeans(n_clusters=k,n_init=10,max_iter=300,random_state=42).fit(a);centers.append(km.cluster_centers_);offset=0
   for i in ix:
    count=np.bincount(km.labels_[offset:offset+len(arrays[i])],minlength=k);offset+=len(arrays[i]);diagnostics.append(dict(label=lab,file_id=rows[i]['file_id'],speaker=rows[i]['speaker_id'],frames=len(arrays[i]),counts=count.tolist(),inertia=float(km.inertia_),iterations=int(km.n_iter_)))
  model=dict(config=c,centers=np.array(centers),scaler=None,labels=LABELS,diagnostics=diagnostics,train_ids=[r['file_id'] for r in rows],scaler_fit_ids=[])
 if c.get('class_unit'):model['centers']=unit(model['centers'])
 return model
def scores(model,a):
 q=a.mean(0);c=model['config'];mu=model['centers']
 if c.get('utterance_l2'):q=unit(q)
 if c.get('matching')=='cosine':return np.max(np.sum(unit(mu)*unit(q),axis=-1),axis=1)
 return -np.min(np.sqrt(np.sum((q-mu)**2,axis=-1)),axis=1)
