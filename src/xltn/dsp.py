"""Numerical core promoted from preflight/scripts/audit.py (no side effects)."""
import numpy as np

def frames(x,sr=16000,frame_ms=30,hop_ms=10,pad_short=False):
 x=np.asarray(x,dtype=np.float64);length=round(sr*frame_ms/1000);hop=round(sr*hop_ms/1000)
 if x.ndim!=1 or length<2 or hop<1:raise ValueError('Invalid framing arguments')
 if len(x)<length:
  if not pad_short:return np.empty((0,length)),np.empty(0,dtype=np.int64)
  if len(x)==0:raise ValueError('Empty signal')
  x=np.pad(x,(0,length-len(x)))
 starts=np.arange(0,len(x)-length+1,hop,dtype=np.int64)
 return np.lib.stride_tricks.sliding_window_view(x,length)[::hop].copy(),starts

def time_features(x,sr=16000,frame_ms=30,hop_ms=10):
 x=np.asarray(x,dtype=np.float64)
 if not len(x) or not np.isfinite(x).all():raise ValueError('Empty/nonfinite signal')
 dc=x.mean();a,starts=frames(x-dc,sr,frame_ms,hop_ms,pad_short=True);windowed=a*np.hamming(a.shape[1]);energy=np.mean(windowed**2,axis=1)
 zc=.5*np.sum(abs(np.diff(np.sign(windowed),axis=1)),axis=1)
 return dict(frames=a,starts=starts,times=(starts+a.shape[1]/2)/sr,energy=energy,energy_db=10*np.log10(np.maximum(energy,1e-12)),ma=np.mean(abs(windowed),axis=1),zcr_count=zc,zcr_rate=zc/(a.shape[1]-1),dc_offset=float(dc),short_padded=len(x)<a.shape[1])

def magnitude_spectrum(a,n_fft=512):
 if n_fft<a.shape[1]:raise ValueError('NFFT must not truncate the frame')
 return abs(np.fft.fft(a*np.hamming(a.shape[1]),n=n_fft,axis=1))
