"""Bounded BT1/BT2 research. Historic runs read-only. No official audio access."""
from pathlib import Path
import argparse,time,pickle,hashlib,copy,sys
import numpy as np
from xltn.artifacts import *
from xltn.data import read_manifest,load_folds,load_audio
from xltn.segmentation import segment
from xltn.common.regions import region
from xltn.common.vowel_features import features as shared_features
from xltn.evaluation import prediction,export_evaluation
from xltn.bt1 import model as fft_model
from xltn.bt1 import advanced as fft_adv
from xltn.bt2 import advanced as mfcc_adv
ROOT=Path.cwd();OLD=Path('experiments/phase02_03/v1');OUT=Path('experiments/bt1_bt2/advanced_v1');DSP=read_json('configs/dsp_baseline.json');LABELS=['a','e','i','o','u'];CONDITIONS=['clean','snr20','snr10','snr0','gain0.5','gain2.0'];DISPLAY={'fft_N512':'FFT512','fft_combined':'FFT-L2','mfcc_K1':'MFCC K1','mfcc_K3':'MFCC K3','mfcc_combined':'MFCC combined K3'}
class Research:
 def __init__(self):
  OUT.mkdir(parents=True,exist_ok=True);self.rows=read_manifest('preflight/manifests/train_vowels.csv',ROOT);self.folds=load_folds('preflight/manifests/proposed_vowel_folds.csv',self.rows);self.audio={r['file_id']:load_audio(ROOT/r['relative_path'])[0] for r in self.rows};self.arrays={};self.summaries=read_json(OUT/'summaries.json') if (OUT/'summaries.json').exists() else {}
  code={str(p):sha256(p) for p in [Path(__file__),Path('src/xltn/bt1/advanced.py'),Path('src/xltn/bt2/advanced.py')]}
  guard=dict(code=code,manifest=sha256('preflight/manifests/train_vowels.csv'),folds=sha256('preflight/manifests/proposed_vowel_folds.csv'),dsp=digest(DSP))
  if (OUT/'guard.json').exists() and read_json(OUT/'guard.json')!=guard:raise ValueError('Source/input changed; use a fresh run ID')
  write_json(OUT/'guard.json',guard)
 def folder(self,name):return OLD/name if (OLD/name/'summary.json').exists() else OUT/'clean'/name
 def summary(self,name):return read_json(self.folder(name)/'summary.json')
 def config(self,name):return self.summary(name)['config']
 def model(self,name,fold):return pickle.loads((self.folder(name)/f'fold{fold}.pkl').read_bytes())
 def score(self,model,a):return fft_model.scores(model,a) if model['config']['family']=='fft' else mfcc_adv.scores(model,a)
 def frontend(self,x,c):
  if c['family']=='fft':return fft_adv.features(x,c,DSP)
  s,_,_=segment(x,DSP,c.get('detector','D0'));r=region(x,s,c.get('region','middle'),DSP)
  return shared_features(x,c,DSP),dict(detector_fallback=s.fallback,region_fallback=r['fallback'],start=s.start,end=s.end,region_start=r['start'],region_end=r['end'],frames=len(r['indices']))
 def features(self,fid,c):
  key=(fid,digest({k:v for k,v in c.items() if k in ['family','nfft','cutoff_ms','band_hz','transform','detector','region']}))
  if key not in self.arrays:self.arrays[key]=self.frontend(self.audio[fid],c)[0]
  return self.arrays[key]
 def train(self,name,c,reuse=None,weights_from=None):
  folder=OUT/'clean'/name
  if (folder/'summary.json').exists():return self.summary(name)
  arrays=[self.features(r['file_id'],c) for r in self.rows];pred=[];fit_s=0;score_s=0;size=0;health=[]
  for fold in range(5):
   tr=[i for i,r in enumerate(self.rows) if self.folds[r['file_id']]!=fold];va=[i for i,r in enumerate(self.rows) if self.folds[r['file_id']]==fold];rows=[self.rows[i] for i in tr];aa=[arrays[i] for i in tr];t=time.perf_counter();weights=None
   if reuse:model=self.model(reuse,fold);model['config']=c
   else:model=fft_model.fit_model(rows,aa,c) if c['family']=='fft' else mfcc_adv.fit_model(rows,aa,c,read_json(OUT/'weights'/f'fold{fold}.json')['weights'] if c.get('weighted_fit') else None)
   if weights_from:
    base=self.model(weights_from,fold);weights,stats=mfcc_adv.fisher_weights(rows,aa,base['scaler']);write_json(OUT/'weights'/f'fold{fold}.json',stats);model['weights']=weights
   fit_s+=time.perf_counter()-t;model['provenance']=dict(guard=read_json(OUT/'guard.json'),fold=fold,train_ids=[r['file_id'] for r in rows],reused_centroids=reuse);folder.mkdir(parents=True,exist_ok=True);(folder/f'fold{fold}.pkl').write_bytes(pickle.dumps(model));size+=model['centers'].nbytes
   if 'diagnostics' in model:write_json(folder/f'fold{fold}_occupancy.json',model['diagnostics'])
   t=time.perf_counter()
   for i in va:
    try:pred.append(prediction(self.rows[i],self.score(model,arrays[i]),LABELS,fold,name))
    except Exception as e:pred.append(prediction(self.rows[i],[],LABELS,fold,name,str(e)))
   score_s+=time.perf_counter()-t
  m=export_evaluation(folder,pred,LABELS);summary=dict(id=name,config=c,**m,fit_seconds=fit_s,predict_seconds=score_s,model_numeric_bytes_mean=size/5,checkpoint_bytes=sum(p.stat().st_size for p in folder.glob('*.pkl')),reuse=reuse)
  write_json(folder/'summary.json',summary);self.summaries[name]=summary;write_json(OUT/'summaries.json',self.summaries);print(name,round(m['accuracy']*140),'/',140,flush=True);return summary
 def corrupt(self,row,condition):
  fid=row['file_id'];x=self.audio[fid];path=OUT/'corruptions'/condition/(fid+'.npz');meta=path.with_suffix('.json')
  if path.exists():
   with np.load(path) as z:y=z['audio']
   return y,read_json(meta)
  seg,_,_=segment(x,DSP);speech=x[seg.start:seg.end];power=float(np.mean(speech**2));seed=int.from_bytes(hashlib.sha256(f'42:{fid}:{condition}'.encode()).digest()[:8],'little');achieved=None
  if condition.startswith('snr'):
   target=float(condition[3:]);noise=np.random.default_rng(seed).normal(size=len(x));noise*=np.sqrt(power/(np.mean(noise[seg.start:seg.end]**2)*10**(target/10)));y=x+noise;achieved=float(10*np.log10(power/np.mean(noise[seg.start:seg.end]**2)))
  elif condition.startswith('gain'):y=x*float(condition[4:])
  else:y=x.copy()
  md=dict(file_id=fid,condition=condition,seed=seed,clean_D0_start=seg.start,clean_D0_end=seg.end,speech_power=power,achieved_snr=achieved,peak=float(abs(y).max()),above_full_scale_count=int((abs(y)>1).sum()),above_full_scale_fraction=float((abs(y)>1).mean()),hard_clipped=False,audio_array_sha256=hashlib.sha256(y.tobytes()).hexdigest(),source_sha256=row['sha256'])
  path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,audio=y);write_json(meta,md);return y,md
 def benchmark(self,name):
  for condition in CONDITIONS:
   folder=OUT/'robustness'/name/condition
   if (folder/'benchmark.json').exists():continue
   if condition=='clean':
    p=read_csv(self.folder(name)/'predictions.csv');m=export_evaluation(folder,p,LABELS);write_json(folder/'benchmark.json',dict(id=name,condition=condition,**m,reused_clean=True,runtime_s=None));continue
   c=self.config(name);models={f:self.model(name,f) for f in range(5)};pred=[];diagnostics=[];started=time.perf_counter()
   for row in self.rows:
    fold=self.folds[row['file_id']];y,md=self.corrupt(row,condition)
    try:
     # Cache deterministic features only, shared across methods with identical frontend.
     key=digest(dict(content=md['audio_array_sha256'],frontend={k:v for k,v in c.items() if k in ['family','nfft','cutoff_ms','band_hz','transform','detector','region']},dsp=DSP));p=OUT/'feature_cache'/condition/(key+'.npz');j=p.with_suffix('.json')
     if p.exists():
      with np.load(p) as z:a=z['features']
      d=read_json(j)
     else:
      a,d=self.frontend(y,c);p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,features=a);write_json(j,d)
     pred.append(prediction(row,self.score(models[fold],a),LABELS,fold,name));diagnostics.append(dict(file_id=row['file_id'],condition=condition,**d))
    except Exception as e:pred.append(prediction(row,[],LABELS,fold,name,str(e)))
   runtime=time.perf_counter()-started;m=export_evaluation(folder,pred,LABELS);write_json(folder/'fallbacks.json',diagnostics);write_json(folder/'benchmark.json',dict(id=name,condition=condition,**m,runtime_s=runtime,reused_clean=False,detector_fallback_count=sum(bool(d['detector_fallback']) for d in diagnostics),region_fallback_count=sum(bool(d['region_fallback']) for d in diagnostics),timing_scope='corruption/cache IO + frontend + scoring, excludes plot; cache warm status affects comparability'));print('robust',name,condition,round(m['accuracy']*140),flush=True)
 def initial(self):
  for name in DISPLAY:self.benchmark(name)
  diagnostic=[]
  for row in self.rows:
   x=self.audio[row['file_id']];s,_,_=segment(x,DSP);r=region(x,s,'middle',DSP);a,_=__import__('xltn.features',fromlist=['fft_features']).fft_features(x[s.start:s.end],DSP,512);base=fft_adv.transform(a,dict(transform='l2'))[r['indices']]
   for gain in [.5,2.]:
    b,_=__import__('xltn.features',fromlist=['fft_features']).fft_features((x*gain)[s.start:s.end],DSP,512);other=fft_adv.transform(b,dict(transform='l2'))[r['indices']];diagnostic.append(dict(file_id=row['file_id'],gain=gain,max_abs_feature_error=float(abs(other-base).max()),scope='fixed clean crop/grid only; not E2E accuracy'))
  write_csv(OUT/'fixed_crop_gain_diagnostic.csv',diagnostic)
 def advanced(self):
  base=read_json(OLD/'fft_N512/summary.json')['config'];screen=[self.train(f'fft_cep_{q}ms',dict(base,cutoff_ms=q)) for q in [.5,1.,2.]];winner=max(screen,key=lambda s:(s['accuracy'],-s['config']['cutoff_ms']));best=winner['id'];q=winner['config']['cutoff_ms']
  # A bounded one normalization contrast is justified by raw envelope vs raw FFT, even if below L2.
  potential=winner['accuracy']>self.summary('fft_N512')['accuracy'];write_json(OUT/'C10_screen_decision.json',dict(best=best,potential=potential,criterion='raw envelope clean accuracy exceeds raw FFT baseline'))
  if potential:self.train('fft_cep_l2',dict(winner['config'],transform='l2'))
  for name in [s['id'] for s in screen]+(['fft_cep_l2'] if potential else []):self.benchmark(name)
  # Reassess K for framewise standardized D2, reusing K3 exactly.
  bc=self.config('mfcc_combined');capacity=[self.summary('mfcc_combined')]+[self.train(f'mfcc_capacity_K{k}',dict(bc,k=k)) for k in [2,4,5]]
  highest=max(s['accuracy'] for s in capacity);bestcap=self.summary('mfcc_combined') if self.summary('mfcc_combined')['accuracy']>=highest else sorted(capacity,key=lambda s:(-s['accuracy'],s['config']['k']))[0];name=bestcap.get('id','mfcc_combined');c=bestcap['config']
  for tau in [.1,1.,10.]:self.train(f'mfcc_soft_tau{tau}',dict(c,tau=tau),reuse=name)
  fisher=self.train('mfcc_fisher_score',dict(c,fisher_scoring=True),reuse=name,weights_from=name)
  # Gate on at least two extra correct files, not a target accuracy; no seed search.
  if fisher['accuracy']*140>=bestcap['accuracy']*140+2-1e-8:self.train('mfcc_fisher_fit',dict(c,weighted_fit=True))
  write_json(OUT/'stage_selection.json',dict(cepstrum_raw_best=best,capacity_selected=name,capacity_k=c['k'],fisher_weighted_fit_executed=fisher['accuracy']*140>=bestcap['accuracy']*140+2-1e-8))
  # Conditional C14: if MFCC combined loses >=10pp at SNR10 or gain, test just RobustScaler + c0 suppression, no cross-product.
  clean=self.summary('mfcc_combined')['accuracy'];bad=any(clean-read_json(OUT/'robustness/mfcc_combined'/cond/'metrics.json')['accuracy']>=.1 for cond in ['snr10','gain0.5','gain2.0'])
  write_json(OUT/'C14_gate.json',dict(triggered=bad,criterion='>=10pp degradation at SNR10 or gain vs clean',reference='mfcc_combined'))
  if bad:
   self.train('mfcc_robust_scaler',dict(c,robust_scaler=True));self.train('mfcc_c0_suppressed',dict(c,suppress_c0=True))
  # Frequency bands are justified by formant source ranges and failed broadband noisy bins; no smoothing x band Cartesian product.
  noisy=read_json(OUT/'robustness/fft_combined/snr10/metrics.json')['accuracy']<self.summary('fft_combined')['accuracy']-.1
  write_json(OUT/'C11_gate.json',dict(triggered=noisy,criterion='FFT-L2 loses >10pp at SNR10; evaluate three predeclared speech bands'))
  if noisy:
   self.train('fft_band2000',dict(self.config('fft_combined'),band_hz=2000));self.train('fft_band4000',dict(self.config('fft_combined'),band_hz=4000))
   # full0-8k equals existing FFT-L2; no retraining.
 def final(self):
  for name in self.summaries:self.benchmark(name)
  write_json(OUT/'all_clean_summaries.json',{**{n:self.summary(n) for n in DISPLAY},**self.summaries})

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['initial','advanced','final']);a=p.parse_args();r=Research();getattr(r,a.stage)()
if __name__=='__main__':main()
