"""Phase00 MFCC convention via librosa mel/DCT on explicit power spectrum."""
from pathlib import Path
import numpy as np,librosa
from .dsp import frames,magnitude_spectrum
from .artifacts import digest,source_hash,write_json

FEATURE_VERSION='phase01-fullcrop-grid-v1'
def warp_power_spectrum(power, sample_rate, n_fft, factor):
    """Map input frequencies to warped frequencies, fixing DC and Nyquist."""
    if factor == 1.0:
        return power
    nyquist = sample_rate / 2
    pivot = min(0.9 * nyquist, 0.9 * nyquist / factor)
    frequencies = np.fft.rfftfreq(n_fft, 1 / sample_rate)
    source = np.interp(frequencies, [0, factor * pivot, nyquist], [0, pivot, nyquist])
    return np.stack([np.interp(source, frequencies, frame) for frame in power])


def extract(x,config, *, warp_factor=1.0):
 sr=config['audio']['sample_rate'];f=config['framing'];p=config['mfcc'];x=np.asarray(x,dtype=np.float64);x=x-x.mean();emph=np.r_[x[0],x[1:]-p['preemphasis']*x[:-1]];a,starts=frames(emph,sr,f['frame_ms'],f['hop_ms'],pad_short=True);S=abs(np.fft.rfft(a*np.hamming(a.shape[1]),n=p['n_fft']))**2
 S=warp_power_spectrum(S,sr,p['n_fft'],warp_factor)
 bank=librosa.filters.mel(sr=sr,n_fft=p['n_fft'],n_mels=p['n_mels'],fmin=p['fmin'],fmax=p['fmax'],htk=True,norm=None,dtype=np.float64);logmel=np.log(np.maximum(bank@S.T,p['log_floor']));static=librosa.feature.mfcc(S=logmel,n_mfcc=13,dct_type=2,norm='ortho',lifter=0).T
 d1=librosa.feature.delta(static.T,width=p['delta_width'],order=1,mode='nearest').T;d2=librosa.feature.delta(static.T,width=p['delta_width'],order=2,mode='nearest').T;full=np.c_[static,d1,d2]
 if p.get('center_c0', False):
  # One offset per recording, after derivative extraction and before fold scaling.
  full[:, 0] -= full[:, 0].mean()
 if not np.isfinite(full).all():raise ValueError('Nonfinite MFCC')
 return full,starts

def fft_features(x,config,n_fft=512):
 f=config['framing'];a,starts=frames(x-x.mean(),config['audio']['sample_rate'],f['frame_ms'],f['hop_ms'],pad_short=True);return magnitude_spectrum(a,n_fft),starts

class FeatureCache:
 """Utterance-local deterministic features only; learned transforms never stored here."""
 def __init__(self,root,config,manifest_sha,code_sha=None):
  self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.config=config;self.manifest_sha=manifest_sha;self.code_sha=code_sha or source_hash();self.records=[]
 def get(self,row,x,seg,region):
  key=digest(dict(content=row['sha256'],manifest=self.manifest_sha,segmentation=self.config['segmentation'],stable=self.config['stable_region'],audio=self.config['audio'],framing=self.config['framing'],features=self.config['mfcc'],code=self.code_sha,version=FEATURE_VERSION,detector=seg.method,crop=[seg.start,seg.end]))
  path=self.root/(key+'.npz');hit=path.exists()
  if hit:
   with np.load(path,allow_pickle=False) as d:full=d['mfcc39'];starts=d['frame_starts']
  else:
   full,relative=extract(x[seg.start:seg.end],self.config);starts=relative+seg.start
   temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,mfcc39=full,frame_starts=starts);temp.replace(path)
  if not np.array_equal(starts,region['frame_starts']) or not np.isfinite(full).all():raise ValueError('Cache frame grid mismatch')
  self.records.append(dict(file_id=row['file_id'],method=seg.method,key=key,path=str(path.relative_to(Path.cwd())) if path.is_relative_to(Path.cwd()) else str(path),hit=hit,frames=len(full),dimension=39,manifest_sha256=self.manifest_sha,content_sha256=row['sha256'],code_sha256=self.code_sha))
  return full
