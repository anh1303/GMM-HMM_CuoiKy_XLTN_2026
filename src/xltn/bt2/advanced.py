"""C12 soft scoring, C13 speaker-summary Fisher weights; optional C14 scaling."""
import numpy as np
from scipy.special import logsumexp
from sklearn.preprocessing import RobustScaler,StandardScaler
from .model import fit_model as base_fit,scores as base_scores,LABELS

def fisher_weights(rows,arrays,scaler):
 # One mean per speaker/class, equal speaker mass within each class. Classes have equal mass.
 by=[]
 for lab in LABELS:
  speakers=sorted({r['speaker_id'] for r in rows if r['label_id']==lab});means=[]
  for speaker in speakers:
   means.append(np.mean([scaler.transform(a).mean(0) for r,a in zip(rows,arrays) if r['speaker_id']==speaker and r['label_id']==lab],axis=0))
  by.append(np.array(means))
 mu=np.array([a.mean(0) for a in by]);grand=mu.mean(0);between=np.mean((mu-grand)**2,axis=0);within=np.mean([np.mean((a-m)**2,axis=0) for a,m in zip(by,mu)],axis=0)
 w=np.clip(between/(within+1e-6),.1,10);w=w/w.mean()
 return w,dict(estimator='equal speaker-class utterance means; equal class mass; standardized coordinates',between=between.tolist(),within=within.tolist(),epsilon=1e-6,clip_before_normalization=[.1,10],weights=w.tolist(),fit_ids=[r['file_id'] for r in rows])

def fit_model(rows,arrays,c,weights=None):
 if not c.get('robust_scaler') and not c.get('suppress_c0') and not c.get('weighted_fit'):return base_fit(rows,arrays,c)
 scaler=(RobustScaler() if c.get('robust_scaler') else StandardScaler()).fit(np.vstack(arrays))
 a=[scaler.transform(x) for x in arrays]
 if c.get('suppress_c0'):
  for x in a:x[:,0]=0
 if c.get('weighted_fit'):a=[x*np.sqrt(weights) for x in a]
 inner=dict(c,standardize=False);model=base_fit(rows,a,inner);model.update(scaler=scaler,config=c,scaler_fit_ids=[r['file_id'] for r in rows])
 if weights is not None:model['weights']=weights
 return model

def scores(model,a):
 c=model['config']
 if not any(k in c for k in ['tau','fisher_scoring','weighted_fit','suppress_c0','robust_scaler']):return base_scores(model,a)
 if model['scaler'] is not None:a=model['scaler'].transform(a)
 if c.get('suppress_c0'):a[:,0]=0
 if c.get('weighted_fit'):a=a*np.sqrt(model['weights'])
 d=np.sum((a[:,None,None,:]-model['centers'][None,:,:,:])**2*(model['weights'] if c.get('fisher_scoring') else 1),axis=-1)
 if c.get('tau'):
  tau=c['tau'];values=-tau*(logsumexp(-d/tau,axis=-1)-np.log(d.shape[-1]))
 else:values=d.min(axis=-1)
 return -values.mean(axis=0)
