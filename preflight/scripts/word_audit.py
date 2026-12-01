from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path('preflight/.mpl').resolve()))
import json,csv,re,zipfile,xml.etree.ElementTree as ET,unicodedata,time,pickle,collections
import numpy as np,soundfile as sf
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import librosa
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from hmmlearn.hmm import GMMHMM
from audit import FIELDS,readrow,measures,frames,csvout,dump
from reference_checks import mfcc
P=Path('preflight');root=P/'downloads/words/train'
def main():
 with zipfile.ZipFile(P/'downloads/words/TextLabels.docx') as z:
  raw=z.read('word/document.xml');r=ET.fromstring(raw);ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'};cells=[]
  for row in r.findall('.//w:tr',ns):
   values=[''.join(t.text or '' for t in c.findall('.//w:t',ns)).strip() for c in row.findall('w:tc',ns)]
   cells+=values
 pairs={}
 for i,c in enumerate(cells[:-1]):
  if re.fullmatch('VC\d{3}',c):pairs[c]=unicodedata.normalize('NFC',cells[i+1])
 assert len(pairs)==52 and set(pairs)=={f'VC{i:03d}' for i in range(1,53)},pairs
 csvout(P/'manifests/word_labels.csv',[dict(label_id=k,label_raw=v) for k,v in sorted(pairs.items())])
 schema=dict(container='DOCX ZIP; word/document.xml UTF-8 no BOM',delimiter='table cell pairs; 4 code-word pairs per row, not a delimited TXT file',n_labels=len(pairs),duplicate_raw_labels=len(pairs)-len(set(pairs.values())),ordering='row-major table is 1,14,27,40,2,15,...; do NOT map by row position',filename_join='speaker prefix A..T + numeric suffix i -> VC zero padded 3 digits i; all names and ranges checked',mapping_scope='structural numeric-code join with supplied TextLabels; spoken-content verification by human remains recommended',unicode='NFC output; preserve downloaded DOCX',bom=raw.startswith(b'\xef\xbb\xbf'))
 rows=[];stats=[];seen={};hashes={};wave={}
 for i,p in enumerate(sorted(root.rglob('*'))):
  if p.suffix.lower()!='.wav':continue
  mat=re.fullmatch(r'([A-T])(\d+)\.wav',p.name,re.I);assert mat and mat[1].upper()==p.parent.name,(p,mat)
  label=f'VC{int(mat[2]):03d}';assert label in pairs
  r,pcm,m=readrow(p,'train_word',len(rows)+1,p.parent.name);r['label_id']=label;r['label_raw']=pairs[label];r['notes']='numeric suffix join to explicit VC id; energy heuristic not ground truth';rows.append(r)
  seen.setdefault((r['speaker_id'],label),[]).append(r['file_id']);hashes.setdefault(r['sha256'],[]).append(r['file_id']);
  if m is None:continue
  x,sr=sf.read(p);wave[r['file_id']]=(x,sr,m)
  E=m['E'];mask=m['mask'];idx=np.flatnonzero(mask);speech=E[mask];quiet=E[~mask];snr=float(10*np.log10(np.median(speech)/max(np.median(quiet),1e-12))) if len(speech) and len(quiet) else None
  stats.append(dict(file_id=r['file_id'],speaker_id=r['speaker_id'],label_id=label,duration_s=r['duration_s'],rms=r['rms'],peak=r['peak'],clipping_ratio=r['clipping_ratio'],dc_offset=r['dc_offset'],silence_ratio_est=r['silence_ratio_est'],speech_span_s=(m['en']-m['st'])/sr,frames_raw=len(E),frames_trimmed=max(0,1+(m['en']-m['st']-round(sr*.03))//round(sr*.01)),snr_proxy_db=snr,internal_inactive_frames=int((~mask[idx[0]:idx[-1]+1]).sum()) if len(idx) else 0))
 csvout(P/'manifests/train_words.csv',rows,FIELDS);csvout(P/'word_train_summary.csv',stats);csvout(P/'train_summary_all.csv',[dict(dataset='vowels',**r) for r in csv.DictReader((P/'train_summary.csv').open())]+[dict(dataset='words',frames_middle='',speech_start_s='',speech_end_s='',**r) for r in stats],['dataset']+list(next(csv.DictReader((P/'train_summary.csv').open())).keys()))
 # exact canonical PCM hash for word duplicates, already decoded; compare manifests for cross datasets byte collisions
 pcm={}
 for r in rows:
  x,sr=sf.read(r['relative_path'],dtype='float64',always_2d=True);import hashlib
  h=hashlib.sha256(f'{sr}:{x.shape}'.encode()+x.astype('<f8').tobytes()).hexdigest();pcm.setdefault(h,[]).append(r['file_id'])
 vowel_hash={r['sha256'] for r in csv.DictReader((P/'manifests/train_vowels.csv').open())};test_hash={r['sha256'] for r in csv.DictReader((P/'manifests/test_vowels_integrity.csv').open())}
 q={k:dict(zip(['min','p05','median','p95','max'],map(float,np.percentile([s[k] for s in stats if s[k] is not None],[0,5,50,95,100])))) for k in ['duration_s','rms','peak','silence_ratio_est','speech_span_s','frames_raw','frames_trimmed','snr_proxy_db','internal_inactive_frames']}
 res=dict(status='PASS',n_files=len(rows),n_speakers=len(set(r['speaker_id'] for r in rows)),n_labels=len(pairs),sample_rates=dict(collections.Counter(str(r['sample_rate']) for r in rows)),channels=dict(collections.Counter(str(r['channels']) for r in rows)),subtypes=dict(collections.Counter(r['subtype'] for r in rows)),files_per_label=dict(collections.Counter(r['label_id'] for r in rows)),files_per_speaker=dict(collections.Counter(r['speaker_id'] for r in rows)),decode_failures=sum(r['decode_status']!='PASS' for r in rows),zero_files=sum(r['peak']==0 for r in rows),clipped_files=sum(r['clipping_ratio']>0 for r in rows),short_utterance_files=sum(r['duration_s']<.1 for r in rows),missing_pairs=[(s,l) for s in 'ABCDEFGHIJKLMNOPQRST' for l in pairs if (s,l) not in seen],repeated_pairs=[k for k,v in seen.items() if len(v)>1],byte_duplicates=[v for v in hashes.values() if len(v)>1],pcm_duplicates=[v for v in pcm.values() if len(v)>1],vowel_train_byte_collisions=[r['file_id'] for r in rows if r['sha256'] in vowel_hash],vowel_test_integrity_byte_collisions=[r['file_id'] for r in rows if r['sha256'] in test_hash],quantiles=q,total_frames_raw=sum(s['frames_raw'] for s in stats),total_frames_trimmed=sum(s['frames_trimmed'] for s in stats),schema=schema)
 dump(P/'logs/word_audit_results.json',res)
 fig,axs=plt.subplots(2,3,figsize=(12,7))
 for ax,k in zip(axs.flat,['duration_s','rms','silence_ratio_est','speech_span_s','frames_trimmed','snr_proxy_db']):ax.hist([s[k] for s in stats if s[k] is not None],bins=25);ax.set_title(k);ax.set_ylabel('Word train files')
 fig.tight_layout();fig.savefig(P/'figures/word_train_distributions.png',dpi=140);plt.close(fig)
 chosen=[next(r for r in rows if r['speaker_id']=='A' and r['label_id']==f'VC{i:03d}') for i in [1,8,9,20,34,35,38,52]]
 for r in chosen:
  x,sr,m=wave[r['file_id']];fig,axs=plt.subplots(5,1,figsize=(10,9),sharex=True);axs[0].plot(np.arange(len(x))/sr,x,lw=.4);axs[0].set_title(f"{r['file_id']} {r['label_id']} {r['label_raw']} — heuristic bounds")
  for ax in axs:ax.axvline(m['st']/sr,color='r');ax.axvline(m['en']/sr,color='r')
  axs[1].plot(m['t'],m['E']);axs[1].set_ylabel('STE');axs[2].plot(m['t'],m['MA']);axs[2].set_ylabel('MA');axs[3].plot(m['t'],m['Z']);axs[3].set_ylabel('ZC count');spec=20*np.log10(np.maximum(abs(np.fft.rfft(m['a']*np.hamming(m['a'].shape[1]),n=1024)),1e-10));axs[4].imshow(spec.T,aspect='auto',origin='lower',extent=[m['t'][0],m['t'][-1],0,sr/2],vmin=spec.max()-80,vmax=spec.max());axs[4].set_ylabel('Hz');axs[4].set_xlabel('Time (s)');fig.tight_layout();fig.savefig(P/'figures'/f"word_example_{r['label_id']}.png",dpi=120);plt.close(fig)
 hard=sorted(stats,key=lambda x:(-x['clipping_ratio'],-x['silence_ratio_est'],x['frames_trimmed']))[:15];csvout(P/'manifests/manual_review_words.csv',[dict(file_id=s['file_id'],label_id=s['label_id'],reason='high silence/clipping or short frames; check weak consonants, internal pauses',reference_boundary='UNANNOTATED') for s in hard])
 folds=[]
 for fold,(_,val) in enumerate(GroupKFold(5).split(rows,groups=[r['speaker_id'] for r in rows])):
  for i in val:folds.append(dict(file_id=rows[i]['file_id'],speaker_id=rows[i]['speaker_id'],validation_fold=fold))
 csvout(P/'manifests/proposed_word_folds.csv',folds)
 occ=[]
 for label in sorted(pairs):
  n=sum(s['frames_trimmed'] for s in stats if s['label_id']==label)
  for st in range(3,8):
   for mix in [1,2,3]:occ.append(dict(label=label,n_frames=n,states=st,mixtures=mix,nominal_frames_per_state_mixture=n/(st*mix),emission_parameters_39d=st*(mix*78+mix-1),note='nominal uniform allocation; not actual occupancy'))
 csvout(P/'word_nominal_occupancy.csv',occ)
 from word_smoke import run_smoke
 run_smoke(rows,wave)
 print(json.dumps(res,indent=2))
if __name__=='__main__':main()
