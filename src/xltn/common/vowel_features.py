"""Deterministic vowel frontend; DSP config supplied explicitly."""
import numpy as np
from xltn.features import fft_features,extract
from xltn.segmentation import segment
from .regions import region
def features(x,c,config,mfcc_full=None):
 s,_,_=segment(x,config,c.get('detector','D0'));r=region(x,s,c.get('region','middle'),config)
 if c['family']=='fft':
  a,_=fft_features(x[s.start:s.end],config,c['nfft'])
  if c.get('transform')=='l2':a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
  if c.get('transform')=='log':a=np.log1p(a)
 else:a=mfcc_full if mfcc_full is not None else extract(x[s.start:s.end],config)[0]
 return a[r['indices'],:13] if c['family']=='mfcc' else a[r['indices']]
