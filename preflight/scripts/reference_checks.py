"""Explicit ports/sanity checks; no official test input, no BT1-4 classifiers."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path('preflight/.mpl').resolve()))
import json,time,pickle,itertools,platform,subprocess,importlib.metadata as md,csv
import numpy as np,soundfile as sf
from scipy.fft import dct
from scipy.special import logsumexp
from scipy.signal import find_peaks, freqz
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GMMHMM
import librosa
from audit import frames,measures,csvout,dump
P=Path('preflight'); F=P/'figures'; rng=np.random.default_rng(42);result={}
def check(name,condition):
 if not condition:raise AssertionError(name)
 return True

def mfcc(x,sr):
 # no center/padding, DC removal, continuous pre-emphasis, symmetric Hamming
 x=x-x.mean(); x=np.r_[x[0],x[1:]-.97*x[:-1]]
 a,t=frames(x,sr); S=abs(np.fft.rfft(a*np.hamming(a.shape[1]),n=512))**2
 hz=np.fft.rfftfreq(512,1/sr); mel=lambda f:2595*np.log10(1+f/700)
 edges=700*(10**(np.linspace(mel(0),mel(sr/2),28)/2595)-1)
 bank=np.maximum(0,np.minimum((hz[None,:]-edges[:-2,None])/(edges[1:-1]-edges[:-2])[:,None],(edges[2:,None]-hz[None,:])/(edges[2:]-edges[1:-1])[:,None]))
 lm=np.log(np.maximum(S@bank.T,1e-12)); c=dct(lm,type=2,norm='ortho',axis=1)[:,:13]
 return c,lm,S,bank

def main():
 train=list(csv.DictReader((P/'manifests/train_vowels.csv').open()));r=train[0];x,sr=sf.read(r['relative_path']);m=measures(x,sr)
 # R1 synthetic and train lab-port exercise
 syn={}
 for name,s in [('silence',np.zeros(16000)),('sine',.3*np.sin(2*np.pi*1000*np.arange(16000)/16000)),('noise',rng.normal(0,.05,16000))]:
  z=measures(s,16000);syn[name]={'frames':len(z['E']),'E_mean':float(z['E'].mean()),'Z_count_mean':float(z['Z'].mean()),'VUS_labels':np.unique(z['vus']).tolist()};check(name+' finite',np.isfinite(z['E']).all());check('frame count',len(z['E'])==98)
 result['R1']={'status':'PASS','scope':'Python algorithm port on train substitute + synthetic; original lab input missing, original reproduction BLOCKED','train_input':r['file_id'],'synthetic':syn,'VUS_rule':'E>mean(E)/2 -> voiced; else Z>1.5mean(Z)-0.3std(Z,ddof=1) -> unvoiced; else silence; choice fills source blanks','frame_count':'1+floor((D-L)/U), all complete frames; source last-frame classification off-by-one corrected','ZCR':'0.5 sum abs(diff(sign(windowed_frame))); sign(0)=0 as MATLAB sample, count not rate','MA':'mean(abs(Hamming * DC-removed frame)) additional Chapter6 measure'}
 # R2 same audio and reference scale, source FFT1024
 fig,axs=plt.subplots(2,1,figsize=(10,7)); specs=[]
 for ms,h in [(30,10),(5,3)]:
  a,t=frames(x-x.mean(),sr,ms,h);S=abs(np.fft.rfft(a*np.hamming(a.shape[1]),n=1024))**2;specs.append((t,10*np.log10(np.maximum(S,1e-20)),len(a),ms,h))
 vmax=max(s[1].max() for s in specs)
 for ax,(t,s,n,ms,h) in zip(axs,specs):
  ax.imshow(s.T,origin='lower',aspect='auto',extent=[t[0],t[-1],0,sr/2],vmin=vmax-80,vmax=vmax);ax.set_title(f'Train substitute: window {ms}ms hop {h}ms; 10log10(power), common ref=1');ax.set_ylabel('Hz')
 axs[-1].set_xlabel('Time (s)');fig.tight_layout();fig.savefig(F/'frequency_lab.png',dpi=140);plt.close(fig)
 sine=.3*np.sin(2*np.pi*1000*np.arange(480)/16000);fr=np.fft.rfftfreq(1024,1/16000);peak=float(fr[np.argmax(abs(np.fft.rfft(sine*np.hamming(480),n=1024)))])
 check('known peak',peak==1000);check('nyquist',fr[-1]==8000);check('silence log finite',np.isfinite(20*np.log10(np.maximum(abs(np.fft.rfft(np.zeros(480),n=1024)),1e-10))).all())
 # IIT single-segment stft helper is not a sliding STFT; preserve 10*ln magnitude separately
 iit=[];fig,ax=plt.subplots(figsize=(9,4))
 seg=x[m['st']:m['st']+240]
 for name,w in [('rectangular',np.ones(len(seg))),('hamming',np.hamming(len(seg))),('hann',np.hanning(len(seg)))]:
  mag=abs(np.fft.rfft(np.pad(seg*w,(10000,10000))));freq=np.fft.rfftfreq(len(seg)+20000,1/sr);native=10*np.log(np.maximum(mag,1e-10));db=20*np.log10(np.maximum(mag,1e-10));ax.plot(freq,db,label=name);iit.append(dict(window=name,n_fft=len(seg)+20000,native_units='10 ln magnitude, NOT dB',native_finite=bool(np.isfinite(native).all())))
 ax.set_xlim(0,8000);ax.set_xlabel('Hz');ax.set_ylabel('20log10 magnitude');ax.legend();fig.tight_layout();fig.savefig(F/'iit_window_port.png',dpi=140);plt.close(fig)
 np.savez(P/'logs/frequency_arrays.npz',whole_fft=np.fft.rfft(x),whole_freq=np.fft.rfftfreq(len(x),1/sr),frame_fft=np.fft.rfft(seg*np.hamming(len(seg)),n=1024))
 result['R2']={'status':'PASS','scope':'ports with train substitute; original H.22.16k.wav/SA2.wav missing','sine_peak_hz':peak,'nyquist_hz':float(fr[-1]),'spectrogram_frames':[s[2] for s in specs],'iit':iit,'axis_patch':'rfftfreq Hz including Nyquist; source linspace inconsistent and 10*log is natural logarithm','physical_resolution_note':'zero padding changes grid spacing only'}
 # R3 independent continuous HTK triangles vs library; shared spectrum avoids hidden library padding
 c,lm,S,bank=mfcc(x,sr); libbank=librosa.filters.mel(sr=sr,n_fft=512,n_mels=26,fmin=0,fmax=sr/2,htk=True,norm=None,dtype=np.float64)
 lib=librosa.feature.mfcc(S=np.log(np.maximum(libbank@S.T,1e-12)),n_mfcc=13,dct_type=2,norm='ortho',lifter=0).T
 err=float(abs(c-lib).max());bankerr=float(abs(bank-libbank).max());check('MFCC matched formula',np.allclose(c,lib,rtol=1e-10,atol=1e-10))
 dims={}
 for n in [1,2,3,5,len(c)]:
  a=c[:n];d1=librosa.feature.delta(a.T,width=9,order=1,mode='nearest').T;d2=librosa.feature.delta(a.T,width=9,order=2,mode='nearest').T
  dims[str(n)]=[list(a.shape),list(np.c_[a,d1].shape),list(np.c_[a,d1,d2].shape)];check('finite delta',np.isfinite(d2).all())
 fig,axs=plt.subplots(2,1,figsize=(10,6));axs[0].imshow(lm.T,aspect='auto',origin='lower');axs[0].set_ylabel('Mel filter');axs[1].imshow(c.T,aspect='auto',origin='lower');axs[1].set_ylabel('MFCC incl c0');axs[1].set_xlabel('Complete frame index');fig.tight_layout();fig.savefig(F/'mfcc_train.png',dpi=140);plt.close(fig)
 result['R3']={'status':'PASS','input':r['file_id'],'config':dict(sr=16000,frame_ms=30,hop_ms=10,n_fft=512,n_mels=26,fmin=0,fmax=8000,preemphasis=.97,mel='HTK continuous triangles, no area normalization',spectrum='unnormalized power',log='natural; floor 1e-12',dct='II ortho',c0='included, no energy replacement',center=False,padding=False,window='symmetric Hamming',delta='Savitzky-Golay width9 mode nearest; includes short sequences'), 'mfcc_max_abs_error':err,'filter_max_abs_error':bankerr,'comparison_scope':'shared custom power spectrum; library mel bank + DCT; library framing not asserted equal','shapes':dims}
 # R4 standalone seeded EM 2D (chapter method, not book dataset)
 X=np.r_[rng.multivariate_normal([-3,0],[[1,.3],[.3,.7]],300),rng.multivariate_normal([2,2],[[.7,-.2],[-.2,1]],300)]
 g=GaussianMixture(2,covariance_type='full',max_iter=1,warm_start=True,random_state=42,reg_covar=1e-6,tol=1e-6)
 import warnings
 history=[]
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  for i in range(60):
   g.fit(X);history.append(float(g.score(X)))
   if len(history)>2 and 0<=history[-1]-history[-2]<1e-6:break
 eig=np.linalg.eigvalsh(g.covariances_);check('GMM finite monotonic',np.isfinite(history).all() and np.min(np.diff(history))>=-1e-9);check('weights',np.isclose(g.weights_.sum(),1));check('covariance',eig.min()>0)
 fig,axs=plt.subplots(1,2,figsize=(10,4));axs[0].scatter(X[:,0],X[:,1],s=5,c=g.predict_proba(X)[:,0]);axs[1].plot(history,'o-');axs[1].set_xlabel('EM fit step');axs[1].set_ylabel('Average log likelihood');fig.tight_layout();fig.savefig(F/'gmm_em.png',dpi=140);plt.close(fig)
 result['R4']={'status':'SYNTHETIC_ONLY','n_samples':len(X),'seed':42,'history_average_log_likelihood':history,'total_log_likelihood':history[-1]*len(X),'weights':g.weights_.tolist(),'min_cov_eigenvalue':float(eig.min()),'converged_delta_under_1e6':bool(len(history)>1 and abs(history[-1]-history[-2])<1e-6),'note':'No numerical reproduction of book figures; independent 2D mixture generated locally'}
 # toy forward/backward/viterbi exact enumeration, not speech
 pi=np.array([.6,.4]);A=np.array([[.7,.3],[.4,.6]]);B=np.array([[.5,.5],[.1,.9]]);obs=[0,1,0];paths=list(itertools.product(range(2),repeat=3));probs=[]
 for path in paths:probs.append(pi[path[0]]*B[path[0],obs[0]]*A[path[0],path[1]]*B[path[1],obs[1]]*A[path[1],path[2]]*B[path[2],obs[2]])
 alpha=pi*B[:,obs[0]]
 for o in obs[1:]:alpha=(alpha@A)*B[:,o]
 beta=np.ones(2)
 for o in obs[:0:-1]:beta=A@(B[:,o]*beta)
 delta=np.log(pi)+np.log(B[:,obs[0]]);back=[]
 for o in obs[1:]:v=delta[:,None]+np.log(A);back.append(v.argmax(axis=0));delta=v.max(axis=0)+np.log(B[:,o])
 path=[int(delta.argmax())]
 for b in back[::-1]:path.insert(0,int(b[path[0]]))
 check('forward enum',np.isclose(alpha.sum(),sum(probs)));check('backward enum',np.isclose((pi*B[:,obs[0]]*beta).sum(),sum(probs)));check('viterbi enum',tuple(path)==paths[np.argmax(probs)])
 result['toy_hmm']={'status':'SYNTHETIC_ONLY','forward_probability':float(alpha.sum()),'enumeration_probability':float(sum(probs)),'backward_probability':float((pi*B[:,obs[0]]*beta).sum()),'viterbi_path':path,'viterbi_probability':float(np.exp(delta.max()))}
 # R5 separate GMMHMM only one train vowel class, 1 vs 2 mixtures; lengths always supplied
 seq=[];ids=[]
 for row in train:
  if row['label_id']!='a':continue
  y,sr=sf.read(row['relative_path']);v=measures(y,sr);a,_,_,_=mfcc(y[v['st']:v['en']],sr);seq.append(a);ids.append(row['file_id'])
 scaler=StandardScaler().fit(np.vstack(seq));seq=[scaler.transform(s) for s in seq];X=np.vstack(seq);lengths=[len(s) for s in seq];runs=[]
 fig,ax=plt.subplots(figsize=(8,4))
 for mixes in [1,2]:
  h=GMMHMM(n_components=3,n_mix=mixes,covariance_type='diag',n_iter=20,tol=.01,random_state=42,init_params='mcw',params='mcw',min_covar=1e-3)
  h.startprob_=np.array([1.,0,0]);h.transmat_=np.array([[.7,.3,0],[0,.7,.3],[0,0,1.]])
  tick=time.perf_counter();h.fit(X,lengths);runtime=time.perf_counter()-tick;score=h.score(X,lengths);vs,path=h.decode(seq[0],algorithm='viterbi');post=h.predict_proba(X,lengths)
  target=P/f'reference_code/gmmhmm_smoke_mix{mixes}.pkl';target.write_bytes(pickle.dumps(dict(model=h,scaler=scaler)));loaded=pickle.loads(target.read_bytes())['model'];saveerr=abs(loaded.score(X,lengths)-score)
  hist=list(h.monitor_.history);covmin=float(h.covars_.min());check('GMMHMM finite',np.isfinite(score) and np.isfinite(vs));check('GMMHMM covariance',covmin>0);check('GMMHMM normalization',np.allclose(h.transmat_.sum(1),1) and np.isclose(h.startprob_.sum(),1) and np.allclose(h.weights_.sum(1),1));check('save/load exact',saveerr==0)
  runs.append(dict(status='PASS',scope='train-substitute GMMHMM one-class smoke, not recognition evaluation',label='a',utterances=len(seq),file_ids=ids,n_frames=len(X),lengths=lengths,features=13,states=3,mixtures=mixes,iterations=len(hist),max_iterations=20,fit_seconds=runtime,total_log_likelihood=score,monitor_history_total_log_likelihood=hist,monitor_converged_flag=bool(h.monitor_.converged),stopped_by_iteration_cap=len(hist)>=20,actual_delta_converged=bool(len(hist)>1 and 0<=hist[-1]-hist[-2]<.01),min_covariance=covmin,weights=h.weights_.tolist(),state_posterior_frame_mass=post.sum(0).tolist(),save_load_abs_error=saveerr,viterbi_unique_states=np.unique(path).tolist(),topology='fixed self/next left-right; final absorbing; start at 0',scaling='StandardScaler fit only smoke train class a'))
  ax.plot(hist,label=f'mix{mixes}')
 ax.legend();ax.set_xlabel('Baum-Welch iteration');ax.set_ylabel('Total train log likelihood');fig.tight_layout();fig.savefig(F/'gmmhmm_smoke_convergence.png',dpi=140);plt.close(fig)
 result['R5_gmmhmm_smoke']=runs
 # LPC sanity: no class-dependent formant range; top 3 low frequency poles, not ground truth
 formants=[];fig,axs=plt.subplots(2,5,figsize=(16,6))
 for ax,row in zip(axs.flat,[r for l in 'aeiou' for r in [z for z in train if z['label_id']==l][:2]]):
  y,sr=sf.read(row['relative_path']);v=measures(y,sr);center=(v['st']+v['en'])//2;seg=y[max(0,center-240):center+240];seg=seg-seg.mean();seg=np.r_[seg[0],seg[1:]-.97*seg[:-1]]*np.hamming(len(seg));coeff=librosa.lpc(seg,order=18);roots=np.roots(coeff);roots=roots[np.imag(roots)>0];freq=np.angle(roots)*sr/(2*np.pi);bw=-sr/np.pi*np.log(abs(roots));candidates=np.sort(freq[(freq>90)&(freq<5000)&(bw>0)&(bw<700)]);f=candidates[:3];w,H=freqz([1],coeff,worN=2048,fs=sr);env=20*np.log10(np.maximum(abs(H),1e-12));peaks,_=find_peaks(env);peakfreq=w[peaks];dist=[float(np.min(abs(peakfreq-ff))) for ff in f];ok=len(f)==3 and bool(np.all(np.diff(f)>0));formants.append(dict(file_id=row['file_id'],candidates_hz=f.tolist(),ordered_three=ok,envelope_peak_distance_hz=dist,warning='frequency-order sanity only; sorting makes order tautological; no accuracy ground truth'))
  ax.plot(w,env);ax.set_xlim(0,5000);ax.set_title(row['file_id']);ax.set_xlabel('Hz')
 fig.tight_layout();fig.savefig(F/'lpc_sanity.png',dpi=140);plt.close(fig)
 result['formant_sanity']={'status':'PASS','scope':'10 train utterances, one center 30ms frame each; no label-conditioned peak ranges','missing_three':sum(not a['ordered_three'] for a in formants),'records':formants}
 versions={p:md.version(p) for p in ['numpy','scipy','soundfile','scikit-learn','hmmlearn','librosa','matplotlib','numba']}
 env=dict(os=platform.platform(),machine=platform.machine(),cpu=platform.processor(),python=platform.python_version(),versions=versions,seed=42,threads=os.getenv('OPENBLAS_NUM_THREADS'),venv='--system-site-packages; reused installed numerical packages, added librosa/hmmlearn locally')
 dump(P/'logs/environment.json',env);dump(P/'logs/reference_results.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
