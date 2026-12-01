"""Targeted recovery from empty-mixture NaN; no dataset re-audit or parameter search."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path('preflight/.mpl').resolve()))
import time,pickle,json,csv
import numpy as np,soundfile as sf,librosa
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from hmmlearn.hmm import GMMHMM
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from audit import measures,dump
from reference_checks import mfcc
P=Path('preflight')
def run_smoke(rows,wave=None):
 seq=[];ids=[]
 for r in rows:
  if r['label_id']!='VC001':continue
  if wave is None:
   x,sr=sf.read(r['relative_path']);m=measures(x,sr)
  else:x,sr,m=wave[r['file_id']]
  c,_,_,_=mfcc(x[m['st']:m['en']],sr);d1=librosa.feature.delta(c.T,width=9,mode='nearest',order=1).T;d2=librosa.feature.delta(c.T,width=9,mode='nearest',order=2).T;seq.append(np.c_[c,d1,d2]);ids.append(r['file_id'])
 scaler=StandardScaler().fit(np.vstack(seq));seq=[scaler.transform(s) for s in seq];X=np.vstack(seq);lengths=[len(s) for s in seq];runs=[];fig,ax=plt.subplots(figsize=(8,4))
 for mix in [1,2]:
  h=GMMHMM(n_components=3,n_mix=mix,covariance_type='diag',n_iter=20,tol=.01,random_state=42,init_params='',params='mcw',min_covar=.001,weights_prior=1.01,means_weight=.001,covars_prior=0.,covars_weight=.01)
  h.startprob_=np.array([1.,0,0]);h.transmat_=np.array([[.7,.3,0],[0,.7,.3],[0,0,1.]]);h.weights_=np.full((3,mix),1/mix);h.means_=np.zeros((3,mix,39));h.covars_=np.ones((3,mix,39))
  for state in range(3):
   pool=np.vstack([np.array_split(s,3)[state] for s in seq]);km=KMeans(mix,random_state=42,n_init=3).fit(pool);h.means_[state]=km.cluster_centers_;h.covars_[state]=np.maximum(pool.var(0),.001)
  tick=time.perf_counter();h.fit(X,lengths);seconds=time.perf_counter()-tick;score=h.score(X,lengths);decoded=h.decode(seq[0]);hist=list(h.monitor_.history)
  assert np.isfinite(hist).all() and np.isfinite(score) and np.isfinite(decoded[0]) and h.covars_.min()>0
  assert np.allclose(h.weights_.sum(1),1) and np.allclose(h.transmat_.sum(1),1) and np.isclose(h.startprob_.sum(),1)
  path=P/f'reference_code/word_gmmhmm_smoke_mix{mix}.pkl';path.write_bytes(pickle.dumps({'model':h,'scaler':scaler}));loaded=pickle.loads(path.read_bytes())['model'];err=abs(loaded.score(X,lengths)-score);assert err==0
  runs.append(dict(status='PASS',scope='one train word class only; repaired numerical stability; no recognition accuracy',label='VC001',label_raw='Chủ',utterances=len(seq),n_frames=len(X),lengths=lengths,file_ids=ids,features=39,states=3,mixtures=mix,fit_seconds=seconds,iterations=len(hist),history_total_log_likelihood=hist,actual_delta_converged=bool(len(hist)>1 and 0<=hist[-1]-hist[-2]<.01),stopped_by_iteration_cap=len(hist)>=20,min_covariance=float(h.covars_.min()),posterior_state_frame_mass=h.predict_proba(X,lengths).sum(0).tolist(),save_load_abs_error=err,total_log_likelihood=score,initialization='time-third pools then KMeans within state, variance floor .001; fixed start/trans',priors=dict(weights_prior=1.01,means_weight=.001,covars_prior=0.,covars_weight=.01),monitor_note='MAP regularized; observed data likelihood may not be monotonic; retain history'));ax.plot(hist,label=f'mix{mix}')
 ax.legend();ax.set_xlabel('Iteration');ax.set_ylabel('Total train log likelihood');fig.tight_layout();fig.savefig(P/'figures/word_gmmhmm_convergence.png',dpi=140);plt.close(fig);dump(P/'logs/word_smoke_results.json',runs);print(json.dumps(runs,indent=2))
if __name__=='__main__':run_smoke(list(csv.DictReader((P/'manifests/train_words.csv').open())))
