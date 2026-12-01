"""D0 energy span; D1 seeded low islands; D2 equal-length vowel stable region."""
from dataclasses import dataclass,asdict,field
import numpy as np
from .dsp import time_features

@dataclass
class Segment:
 method:str
 start:int
 end:int
 high_db:float
 low_db:float
 fallback:str=''
 flags:list=field(default_factory=list)
 def to_dict(self):return asdict(self)

def runs(mask):
 edges=np.diff(np.r_[False,mask,False].astype(int));return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))

def segment(x,config,method='D0',dataset='vowels',measure=None):
 sr=config['audio']['sample_rate'];d=config['framing'];m=measure if measure is not None else time_features(x,sr,d['frame_ms'],d['hop_ms']);n=len(x)
 if not n or not np.isfinite(x).all() or np.max(abs(x))==0:raise ValueError('Invalid/all-zero audio')
 p=config['segmentation'];db=m['energy_db'];high=float(max(np.percentile(db,p['noise_percentile'])+p['high_above_noise_db'],db.max()-p['peak_dynamic_db']));low=high-p['hysteresis_db'];length=round(sr*d['frame_ms']/1000)
 active=db>high
 idx=np.flatnonzero(active)
 # Preserve Phase00 floating-point boundary convention for D0 compatibility.
 if len(idx):lo=max(0,int((m['times'][idx[0]]-d['frame_ms']/2000)*sr));hi=min(n,int((m['times'][idx[-1]]+d['frame_ms']/2000)*sr))
 else:lo,hi=0,0
 fallback='';flags=['short_frame_zero_pad'] if m['short_padded'] else []
 if method=='D1':
  seeds=runs(db>=high);seeds=[(s,e) for s,e in seeds if e-s>=p['min_high_frames']]
  islands=[]
  for start,end in runs(db>=low):
   if any(s>=start and e<=end for s,e in seeds) and ((end-start-1)*d['hop_ms']+d['frame_ms']>=p['minimum_activity_ms']):islands.append((start,end))
  if islands:
   pad=round(sr*p['padding_ms'][dataset]/1000);lo=max(0,int(m['starts'][islands[0][0]])-pad);hi=min(n,int(m['starts'][islands[-1][1]-1])+length+pad)
  else:fallback='D0:no_qualified_high_run'
 elif method!='D0':raise ValueError('Detector must be D0 or D1')
 if hi-lo<round(sr*p['minimum_crop_ms']/1000):
  # If D1 produced a too-short run, fall back to D0 before full audio.
  if method=='D1' and len(idx):
   lo=max(0,int((m['times'][idx[0]]-d['frame_ms']/2000)*sr));hi=min(n,int((m['times'][idx[-1]]+d['frame_ms']/2000)*sr));fallback='D0:short_D1_crop'
  if hi-lo<round(sr*p['minimum_crop_ms']/1000):lo,hi=0,n;fallback=(fallback+';' if fallback else '')+'FULL:short_or_empty_D0'
 if not 0<=lo<hi<=n:raise ValueError('Invalid sample interval')
 return Segment(method,lo,hi,high,low,fallback,flags),m,active

def region_selection(x,seg,config,method='middle'):
 """Frame indices reference full-crop MFCC grid; all selected frames contained in region."""
 sr=config['audio']['sample_rate'];f=config['framing'];m=time_features(x[seg.start:seg.end],sr,f['frame_ms'],f['hop_ms']);length=round(sr*f['frame_ms']/1000);starts=m['starts']+seg.start;ends=np.minimum(starts+length,seg.end);third=(seg.end-seg.start)//3;lo=seg.start+third;hi=seg.start+2*third
 mid=np.flatnonzero((starts>=lo)&(starts+length<=hi));fallback=''
 if not len(mid):mid=np.array([np.argmin(abs(starts+length/2-(lo+hi)/2))]);fallback='middle:nearest_frame_short_region'
 power=abs(np.fft.rfft(m['frames']*np.hamming(length),n=512));norm=power/np.maximum(np.linalg.norm(power,axis=1,keepdims=True),1e-12);flux=np.r_[0,np.linalg.norm(np.diff(norm,axis=0),axis=1)];active=m['energy_db']>seg.high_db
 selected=mid.copy()
 if method=='D2':
  n=len(mid);options=[];p=config['stable_region']
  for i in range(len(starts)-n+1):
   fraction=float(active[i:i+n].mean())
   if fraction<p['minimum_active_fraction']:continue
   # Only internal adjacent-frame flux, not dependence on frame preceding candidate.
   internal=flux[i+1:i+n];score=float(np.median(internal)) if len(internal) else 0.;score+=p['inactive_penalty']*(1-fraction);options.append((score,i))
  if options:
   _,idx=min(options);selected=np.arange(idx,idx+n);fallback=''
  else:fallback='middle:no_candidate_above_activity_requirement'
 elif method not in ('middle','full'):raise ValueError('Unknown region')
 if method=='full':selected=np.arange(len(starts));fallback=''
 internal=flux[selected[1:]] if len(selected)>1 else np.array([0.])
 return dict(method=method,indices=selected,frame_starts=starts,frame_ends=ends,start=int(starts[selected[0]]),end=int(ends[selected[-1]]),nominal_middle_start=lo,nominal_middle_end=hi,n_frames=int(len(selected)),active_fraction=float(active[selected].mean()),median_flux=float(np.median(internal)),fallback=fallback,active=active,flux=flux)
