"""Read-only Phase00 audit. Official test: decode/hash/structure only."""
from pathlib import Path
import json,csv,hashlib,collections,platform,subprocess,time,os
os.environ.setdefault('MPLCONFIGDIR',str(Path('preflight/.mpl').resolve()))
import numpy as np, soundfile as sf
from scipy import signal
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path('preflight'); F=P/'figures'; SR=16000
FIELDS='file_id relative_path split speaker_id label_id label_raw sample_rate channels subtype n_samples duration_s sha256 decode_status peak rms clipping_ratio dc_offset silence_ratio_est notes'.split()
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def csvout(p,rows,fields=None):
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0])); w.writeheader(); w.writerows(rows)
def frames(x,sr,ms=30,hop=10):
 L=round(sr*ms/1000); H=round(sr*hop/1000)
 if len(x)<L:return np.empty((0,L)),np.array([])
 a=np.lib.stride_tricks.sliding_window_view(x,L)[::H].copy(); return a,(np.arange(len(a))*H+L/2)/sr
def measures(x,sr):
 x=x-x.mean(); a,t=frames(x,sr); w=np.hamming(a.shape[1]); aw=a*w
 E=np.mean(aw**2,axis=1); MA=np.mean(abs(aw),axis=1); Z=.5*np.sum(abs(np.diff(np.sign(aw),axis=1)),axis=1)
 # lab thresholds, explicit completion of missing conditions
 et=E.mean()/2; zt=1.5*Z.mean()-.3*Z.std(ddof=1) if len(Z)>1 else 0
 vus=np.where(E>et,1,np.where(Z>zt,.5,0));
 # independent preliminary energy mask: 10th percentile floor, 6dB above floor, -35dB below peak
 db=10*np.log10(np.maximum(E,1e-12)); threshold=max(np.percentile(db,10)+6,db.max()-35)
 mask=db>threshold; idx=np.flatnonzero(mask)
 st=max(0,int((t[idx[0]]-.015)*sr)) if len(idx) else 0; en=min(len(x),int((t[idx[-1]]+.015)*sr)) if len(idx) else 0
 return dict(x=x,a=a,t=t,E=E,MA=MA,Z=Z,vus=vus,mask=mask,st=st,en=en,threshold=threshold)
def readrow(p,split,i,speaker):
 row=dict.fromkeys(FIELDS,''); row.update(file_id=f'{split}_{i:04d}',relative_path=str(p),split=split,speaker_id=speaker,label_id=p.stem,label_raw=p.stem,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 try:
  inf=sf.info(p); x,sr=sf.read(p,dtype='float64',always_2d=True)
  row.update(sample_rate=sr,channels=inf.channels,subtype=inf.subtype,n_samples=len(x),duration_s=len(x)/sr,decode_status='PASS')
  # canonical PCM hash includes rate and shape; lossless decode comparison, no resampling or gain normalization
  pcm=hashlib.sha256(f'{sr}:{x.shape}'.encode()+x.astype('<f8').tobytes()).hexdigest()
  if split!='test':
   z=x.mean(axis=1); m=measures(z,sr)
   row.update(peak=float(abs(z).max()),rms=float(np.sqrt(np.mean(z*z))),clipping_ratio=float(np.mean(abs(z)>=1-1/32768)),dc_offset=float(z.mean()),silence_ratio_est=float(1-m['mask'].mean()),notes='energy heuristic; not boundary ground truth')
   return row,pcm,m
  return row,pcm,None
 except Exception as e:row.update(decode_status='FAIL',notes=str(e));return row,'',None

def main():
 train=[]; test=[]; hashes={'train':{},'test':{}}; pcmhash={'train':{},'test':{}}; stats=[]; masks={}
 roots={s:next(Path('Data').rglob(n)) for s,n in [('train','NguyenAmHuanLuyen-16k'),('test','NguyenAmKiemThu-16k')]}
 ids={s:{p.name:f'{s.upper()}_S{i+1:02d}' for i,p in enumerate(sorted(roots[s].iterdir())) if p.is_dir()} for s in roots}
 for split,root in roots.items():
  for i,p in enumerate(sorted(root.rglob('*.wav'))):
   r,h,m=readrow(p,split,i+1,ids[split][p.parent.name]);(train if split=='train' else test).append(r)
   hashes[split].setdefault(r['sha256'],[]).append(r['file_id']);pcmhash[split].setdefault(h,[]).append(r['file_id'])
   if m is None:continue
   sr=r['sample_rate']; st,en=m['st'],m['en']; mid=(en-st)//3; nm=max(0,1+(mid-round(.03*sr))//round(.01*sr)); nt=max(0,1+(en-st-round(.03*sr))//round(.01*sr))
   speech=m['E'][m['mask']]; quiet=m['E'][~m['mask']]; snr=float(10*np.log10(np.median(speech)/max(np.median(quiet),1e-12))) if len(speech) and len(quiet) else None
   stats.append(dict(file_id=r['file_id'],speaker_id=r['speaker_id'],label_id=r['label_id'],duration_s=r['duration_s'],rms=r['rms'],peak=r['peak'],clipping_ratio=r['clipping_ratio'],dc_offset=r['dc_offset'],silence_ratio_est=r['silence_ratio_est'],speech_start_s=st/sr,speech_end_s=en/sr,speech_span_s=(en-st)/sr,frames_raw=len(m['a']),frames_trimmed=nt,frames_middle=nm,snr_proxy_db=snr,internal_inactive_frames=int((~m['mask'][np.flatnonzero(m['mask'])[0]:np.flatnonzero(m['mask'])[-1]+1]).sum()) if m['mask'].any() else 0))
   masks[r['file_id']]=m
 csvout(P/'manifests/train_vowels.csv',train,FIELDS);csvout(P/'manifests/train_words.csv',[],FIELDS); csvout(P/'train_summary.csv',stats)
 # test manifest intentionally omits signal measurements
 csvout(P/'manifests/test_vowels_integrity.csv',test,FIELDS)
 overlaps=lambda hs:[dict(train=hs['train'][h],test=hs['test'][h]) for h in hs['train'].keys() & hs['test'].keys() if h]
 raw_id_overlap=sorted(set(ids['train'])&set(ids['test']))
 integrity=dict(status='PASS' if not overlaps(hashes) and not overlaps(pcmhash) and all(r['decode_status']=='PASS' for r in test) else 'FAIL',n_files=len(test),n_speaker_directories=len(ids['test']),decode_failures=[r['file_id'] for r in test if r['decode_status']!='PASS'],sample_rates=dict(collections.Counter(str(r['sample_rate']) for r in test)),byte_overlap=overlaps(hashes),canonical_pcm_overlap=overlaps(pcmhash),within_test_duplicates=[v for v in hashes['test'].values() if len(v)>1],raw_speaker_directory_overlap_count=len(raw_id_overlap),speaker_identity_verified=False,limitations='Directory identifiers cannot establish real speaker independence; no test features, labels distributions, accuracy or threshold fitting. Near-duplicate cross-split audio search NOT_RUN beyond exact PCM hash.')
 dump(P/'test_integrity.json',integrity)
 ref=[]
 for i,p in enumerate(sorted((P/'reference_code/upstream_hmm/datasets').rglob('*.wav'))):
  r,_,_=readrow(p,'reference',i+1,'UNKNOWN');r['label_id']=r['label_raw']=p.parent.name;ref.append(r)
 csvout(P/'manifests/reference_audio.csv',ref,FIELDS)
 summary={k:{q:float(v) for q,v in zip(['min','p05','median','p95','max'],np.percentile([s[k] for s in stats if s[k] is not None],[0,5,50,95,100]))} for k in ['duration_s','rms','peak','clipping_ratio','dc_offset','silence_ratio_est','speech_span_s','frames_raw','frames_trimmed','frames_middle','snr_proxy_db']}
 counts=collections.Counter((r['speaker_id'],r['label_id']) for r in train)
 totals=dict(n_files=len(train),n_speakers=len(ids['train']),labels=dict(collections.Counter(r['label_id'] for r in train)),sample_rates=dict(collections.Counter(str(r['sample_rate']) for r in train)),channels=dict(collections.Counter(str(r['channels']) for r in train)),subtypes=dict(collections.Counter(r['subtype'] for r in train)),decode_failures=sum(r['decode_status']!='PASS' for r in train),zero_files=sum(r['peak']==0 for r in train),clipped_files=sum(r['clipping_ratio']>0 for r in train),short_middle_files=sum(s['frames_middle']<9 for s in stats),missing_pairs=[(s,l) for s in ids['train'].values() for l in 'aeiou' if (s,l) not in counts],repeated_pairs=[k for k,v in counts.items() if v>1],within_train_byte_duplicates=[v for v in hashes['train'].values() if len(v)>1],within_train_pcm_duplicates=[v for v in pcmhash['train'].values() if len(v)>1],total_frames_trimmed=sum(s['frames_trimmed'] for s in stats),total_frames_middle=sum(s['frames_middle'] for s in stats),quantiles=summary)
 dump(P/'logs/audit_results.json',totals)
 fig,axs=plt.subplots(2,3,figsize=(12,7))
 for ax,key in zip(axs.flat,['duration_s','rms','silence_ratio_est','speech_span_s','frames_middle','snr_proxy_db']):ax.hist([s[key] for s in stats if s[key] is not None],bins=18);ax.set_title(key);ax.set_ylabel('Train files')
 fig.tight_layout();fig.savefig(F/'train_distributions.png',dpi=150);plt.close(fig)
 for label in 'aeiou':
  chosen=[r for r in train if r['label_id']==label][:2]
  for r in chosen:
   m=masks[r['file_id']];sr=r['sample_rate'];fig,ax=plt.subplots(5,1,figsize=(11,10),sharex=True)
   ax[0].plot(np.arange(len(m['x']))/sr,m['x'],lw=.4);ax[0].set_title(f"{r['file_id']} /{label}/ train; heuristic bounds")
   st,en=m['st']/sr,m['en']/sr
   for a in ax:
    a.axvline(st,color='r');a.axvline(en,color='r');a.axvspan(st+(en-st)/3,st+2*(en-st)/3,color='green',alpha=.13)
   ax[1].plot(m['t'],m['E']);ax[1].set_ylabel('STE')
   ax[2].plot(m['t'],m['MA']);ax[2].set_ylabel('MA')
   ax[3].plot(m['t'],m['Z'],label='ZC count'); ax[3].plot(m['t'],m['vus']*max(m['Z']),label='VUS scaled');ax[3].legend(loc='upper right')
   a=m['a']*np.hamming(m['a'].shape[1]);spec=20*np.log10(np.maximum(abs(np.fft.rfft(a,n=1024)),1e-10)); ax[4].imshow(spec.T,origin='lower',aspect='auto',extent=[m['t'][0],m['t'][-1],0,sr/2],vmin=spec.max()-80,vmax=spec.max());ax[4].set_ylabel('Hz');ax[4].set_xlabel('Time (s)')
   fig.tight_layout();fig.savefig(F/f"example_{r['file_id']}.png",dpi=120);plt.close(fig)
 # Hard-list selected by descending silence/clipping and shortest middle span; deterministic union
 hard=sorted(stats,key=lambda x:(-x['clipping_ratio'],-x['silence_ratio_est'],x['frames_middle']))[:10]
 for s in sorted(stats,key=lambda x:x['frames_middle']):
  if s not in hard:hard.append(s)
  if len(hard)==15:break
 csvout(P/'manifests/manual_review_train.csv',[dict(file_id=s['file_id'],reason='high clipping/silence ratio or short middle; heuristic ranking',reference_boundary='UNANNOTATED') for s in hard])
 # train-only grouped fold proposal, no classifier training
 from sklearn.model_selection import GroupKFold
 folds=[]
 for fold,(_,val) in enumerate(GroupKFold(5).split(train,groups=[r['speaker_id'] for r in train])):
  for j in val:folds.append(dict(file_id=train[j]['file_id'],speaker_id=train[j]['speaker_id'],validation_fold=fold))
 csvout(P/'manifests/proposed_vowel_folds.csv',folds)
 occupancy=[]
 for label in 'aeiou':
  selected=[s for s in stats if s['label_id']==label]
  for region in ['trimmed','middle']:
   for states in [3,4,5]:
    for mixes in [1,2,3]:
     n=sum(s['frames_'+region] for s in selected);occupancy.append(dict(label=label,region=region,states=states,mixtures=mixes,n_frames=n,nominal_frames_per_state_mixture=n/(states*mixes),emission_parameters_39d=states*(mixes*78+mixes-1),note='uniform nominal support only; correlated frames; not actual posterior occupancy'))
 csvout(P/'nominal_occupancy.csv',occupancy)
 print(json.dumps(totals,indent=2));print('TEST',json.dumps(integrity,indent=2))
if __name__=='__main__':main()
