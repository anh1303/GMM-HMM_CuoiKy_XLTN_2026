"""Additional narrow checks omitted from first run; no retraining required."""
from pathlib import Path
import json,csv,pickle,itertools
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from audit import dump,csvout,measures
import soundfile as sf
P=Path('preflight');r=next(csv.DictReader((P/'manifests/train_vowels.csv').open()));x,sr=sf.read(r['relative_path']);m=measures(x,sr)
# nearest-neighbor categorical interpolation incl constant edge extrapolation
sample_t=np.arange(len(x))/sr;idx=np.searchsorted(m['t'],sample_t);idx=np.clip(idx,1,len(m['t'])-1);left=idx-1;nearest=np.where(abs(sample_t-m['t'][left])<=abs(sample_t-m['t'][idx]),left,idx);vus=m['vus'][nearest];assert set(np.unique(vus)).issubset({0,.5,1});np.savez(P/'logs/vus_interpolation.npz',sample_vus=vus,frame_vus=m['vus'],frame_times=m['t'])
# Exact MML Ch11 running 1D example; no hidden original audio/data needed
X=np.array([-3,-2.5,-1,0,2,4,5.]);mu=np.array([-4.,0,8]);var=np.array([1.,.2,3]);weights=np.ones(3)/3;history=[];updates=[]
for it in range(6):
 ll=norm.logpdf(X[:,None],mu,np.sqrt(var))+np.log(weights);history.append(float(logsumexp(ll,axis=1).sum()));resp=np.exp(ll-logsumexp(ll,axis=1)[:,None]);nk=resp.sum(0);mu=(resp*X[:,None]).sum(0)/nk;var=(resp*(X[:,None]-mu)**2).sum(0)/nk;weights=nk/len(X);updates.append(dict(means=mu.tolist(),variances=var.tolist(),weights=weights.tolist()))
assert np.all(np.diff(history)>=0) and np.all(var>0) and np.isclose(weights.sum(),1)
# book displayed rounded initialization NLL28.3 and first M-step NLL14.4
round_match=round(-history[0],1)==28.3 and round(-history[1],1)==14.4
assert round_match
res=dict(status='PASS',vus_sample_labels=np.unique(vus).tolist(),n_samples=len(vus),mml_running_example=dict(scope='exact numeric data/initialization from MML pp357,366-368; implementation independent',total_log_likelihood_history=history,first_update=updates[0],last_update=updates[-1],matches_book_rounded_initial_and_first_step=round_match),fft_dimension_checks={str(n):dict(full_fft=len(np.fft.fft(m['a'][0],n=n)),rfft=len(np.fft.rfft(m['a'][0],n=n))) for n in [512,1024,2048]})
dump(P/'logs/targeted_results.json',res);print(json.dumps(res,indent=2))
