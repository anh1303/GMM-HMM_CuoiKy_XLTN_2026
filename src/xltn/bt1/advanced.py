"""C10 symmetric real-cepstral envelope; C11 fixed physical bands."""
import numpy as np
from xltn.segmentation import segment
from xltn.common.regions import region
from xltn.features import fft_features

def envelope(magnitude,cutoff_ms,sr=16000):
 n=magnitude.shape[-1];q=round(cutoff_ms*sr/1000)
 if not 0<q<n//2:raise ValueError('Lifter cutoff must be below Nyquist quefrency')
 log=np.log(np.maximum(magnitude,1e-12));cep=np.fft.ifft(log,axis=-1).real
 mask=np.zeros(n);mask[:q+1]=1;mask[-q:]=1
 smooth=np.fft.fft(cep*mask,axis=-1).real
 # Input scales in this project are small. Refuse numerical overflow rather than silently clamp.
 if not np.isfinite(smooth).all() or smooth.max()>700:raise ValueError('Nonfinite/overflow envelope')
 out=np.exp(smooth)
 if not np.isfinite(out).all():raise ValueError('Nonfinite reconstructed envelope')
 return out,cep,mask,smooth

def transform(a,c):
 if c.get('cutoff_ms'):a=envelope(a,c['cutoff_ms'])[0]
 if c.get('band_hz'):
  frequency=np.abs(np.fft.fftfreq(a.shape[1],1/16000));a=a*(frequency<=c['band_hz'])
 if c.get('transform')=='l2':a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
 elif c.get('transform')=='log':a=np.log1p(a)
 return a

def features(x,c,dsp):
 s,_,_=segment(x,dsp,c.get('detector','D0'));r=region(x,s,c.get('region','middle'),dsp)
 a,_=fft_features(x[s.start:s.end],dsp,c.get('nfft',512))
 return transform(a,c)[r['indices']],dict(detector_fallback=s.fallback,region_fallback=r['fallback'],start=s.start,end=s.end,region_start=r['start'],region_end=r['end'],frames=len(r['indices']))
