from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path('preflight/.mpl').resolve()))
import json,csv,hashlib,collections,subprocess,importlib.metadata as md
import numpy as np,soundfile as sf
from sklearn.decomposition import PCA
from scipy.signal import correlate
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from audit import measures,csvout,dump
from reference_checks import mfcc
P=Path('preflight');rows=list(csv.DictReader((P/'manifests/train_vowels.csv').open()));out=[];vec=[];signals=[]
for r in rows:
 x,sr=sf.read(r['relative_path']);m=measures(x,sr);st,en=m['st'],m['en'];third=(en-st)//3;lo=st+third;hi=st+2*third;c,_,_,_=mfcc(x[lo:hi],sr);vec.append(c.mean(0));centers=m['t'];middle=(centers>=lo/sr)&(centers<hi/sr);active=float(m['mask'][middle].mean()) if middle.any() else 0
 out.append(dict(file_id=r['file_id'],label=r['label_id'],middle_active_frame_ratio=active,estimated_internal_inactive_frames=int((~m['mask'][(centers>=st/sr)&(centers<en/sr)]).sum())))
 signals.append(x)
vec=np.array(vec);np.savez(P/'logs/train_middle_features.npz',file_ids=[r['file_id'] for r in rows],mean_mfcc13=vec)
csvout(P/'middle_region_sanity.csv',out)
fig,axs=plt.subplots(1,2,figsize=(12,4));projection=PCA(2).fit_transform(vec[:,1:])
for label in 'aeiou':
 idx=np.array([r['label_id']==label for r in rows]);axs[0].plot(vec[idx].mean(0),label=label);axs[1].scatter(projection[idx,0],projection[idx,1],s=18,label=label)
axs[0].set_title('Descriptive train middle MFCC mean by label');axs[0].set_xlabel('Coefficient incl c0');axs[1].set_title('Train PCA c1..c12, exploratory only');axs[1].set_xlabel('PC1');axs[1].set_ylabel('PC2');axs[0].legend();axs[1].legend();fig.tight_layout();fig.savefig(P/'figures/train_mfcc_distribution.png',dpi=140);plt.close(fig)
# Near duplicate flags only train, normalized full-waveform correlation over all lags. Similar durations required.
flags=[];checked=0;maximum=0
for i,a in enumerate(signals):
 a=a-a.mean();na=np.linalg.norm(a)
 for j in range(i):
  b=signals[j];
  if abs(len(a)-len(b))/max(len(a),len(b))>.05:continue
  b=b-b.mean();nb=np.linalg.norm(b);score=float(np.max(abs(correlate(a,b,method='fft')))/(na*nb));checked+=1;maximum=max(maximum,score)
  if score>.98:flags.append(dict(file_a=rows[i]['file_id'],file_b=rows[j]['file_id'],normalized_full_wave_correlation=score))
# Frame support by class already in nominal_occupancy. Quantiles explicitly not GT
res=dict(train_near_duplicate_check={'candidate_pairs':checked,'duration_relative_tolerance':.05,'full_wave_abs_correlation_flag_threshold':.98,'max_observed':maximum,'flags':flags,'limitations':'not exhaustive edited/time-stretched duplicates; no test audio correlation'},middle_active_fraction={'min':float(min(x['middle_active_frame_ratio'] for x in out)),'median':float(np.median([x['middle_active_frame_ratio'] for x in out])),'files_below_half_active':sum(x['middle_active_frame_ratio']<.5 for x in out)},duration_outliers_iqr=[],train_feature_config='reference_checks.mfcc; 1/3 heuristic span; no per-utterance CMVN; descriptive only')
dur=np.array([len(x)/16000 for x in signals]);q1,q3=np.percentile(dur,[25,75]);res['duration_outliers_iqr']=[rows[i]['file_id'] for i,d in enumerate(dur) if d<q1-1.5*(q3-q1) or d>q3+1.5*(q3-q1)]
dump(P/'logs/supplement_results.json',res)
# local source fingerprints; compare byte hashes from audio manifests at final verification
fingerprints={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for root in ['docs','reference_docs','learning_materials','plan'] for p in Path(root).rglob('*') if p.is_file() and p.name!='.DS_Store'}
dump(P/'logs/source_fingerprints.json',fingerprints)
freeze=subprocess.check_output([str(P/'.venv/bin/python'),'-m','pip','freeze'],text=True);(P/'environment_freeze.txt').write_text(freeze)
print(json.dumps(res,indent=2))
