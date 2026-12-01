"""Acoustic descriptive evidence and final refit; validation-only diagnostics."""
from advanced_research import *
from scipy.signal import correlate,find_peaks
from scipy.spatial.distance import pdist,squareform
from xltn.dsp import frames

def pitch(x):
 a,_=frames(x,16000,80,20,pad_short=True);est=[];strength=[]
 for v in a:
  v=(v-v.mean())*np.hamming(len(v));acf=correlate(v,v,mode='full',method='fft')[len(v)-1:];acf/=max(acf[0],1e-12);lo,hi=40,267;peaks,_=find_peaks(acf[lo:hi+1]);peaks=peaks+lo
  if len(peaks):
   j=peaks[np.argmax(acf[peaks])]
   if acf[j]>=.5:est.append(16000/j);strength.append(float(acf[j]))
 return dict(f0_median_hz=float(np.median(est)) if est else None,f0_iqr_hz=float(np.percentile(est,75)-np.percentile(est,25)) if est else None,accepted_pitch_frames=len(est),pitch_total_frames=len(a),median_acf_peak=float(np.median(strength)) if strength else None)

def main():
 r=Research();allnames=list(r.summaries);clean={n:r.summary(n) for n in list(DISPLAY)+allnames}
 # Select on clean OOF, tie prefer existing then lower K. Robustness reported as separate trade-off.
 fft='fft_combined';mfcc='mfcc_combined'
 for name in allnames:
  if 'without_' in name:continue
  c=clean[name]['config'];current=fft if c['family']=='fft' else mfcc
  if clean[name]['accuracy']>clean[current]['accuracy'] or (clean[name]['accuracy']==clean[current]['accuracy'] and c.get('k',1)<clean[current]['config'].get('k',1)):
   if c['family']=='fft':fft=name
   else:mfcc=name
 write_json(OUT/'final_selection.json',dict(fft=fft,mfcc=mfcc,criterion='clean pooled OOF; prefer incumbent on exact tie except smaller K. Robustness trade-offs reported separately. Post-selection development evidence.'))
 # Record all per-utterance diagnostic values, not just selected illustration clips.
 acoustic=[];frame_contributions=[]
 for row in r.rows:
  x=r.audio[row['file_id']];s,_,_=segment(x,DSP);rr=region(x,s,'middle',DSP);v=x[rr['start']:rr['end']];a=shared_features(x,r.config('mfcc_K3'),DSP);raw,_=__import__('xltn.features',fromlist=['fft_features']).fft_features(x[s.start:s.end],DSP,512);avg=raw[rr['indices']].mean(0);env=fft_adv.envelope(avg[None,:],1.)[0][0];db=20*np.log10(np.maximum(env[:257],1e-12));peaks,prop=find_peaks(db,distance=6,prominence=2);peaks=peaks[(peaks*16000/512>=200)&(peaks*16000/512<=4000)]
  acoustic.append(dict(file_id=row['file_id'],speaker_id=row['speaker_id'],label=row['label_id'],fold=r.folds[row['file_id']],**pitch(v),envelope_peak_candidates_hz=(peaks[:4]*16000/512).tolist(),mfcc_mean=a.mean(0).tolist(),rms=float(np.sqrt(np.mean(v*v)))))
  for reg in ['middle','D2']:
   z=region(x,s,reg,DSP);frame_contributions.append(dict(file_id=row['file_id'],speaker_id=row['speaker_id'],label=row['label_id'],region=reg,frames=z['n_frames']))
 write_json(OUT/'analysis/acoustic_all.json',acoustic);write_csv(OUT/'analysis/speaker_frame_contributions.csv',frame_contributions)
 # Matched controlled example lists: lexicographically first gained/lost, plus first errors.
 contrasts=[('fft_N512','fft_combined'),('mfcc_K3','mfcc_framewise'),('mfcc_combined',mfcc)];examples=[]
 for before,after in contrasts:
  p={z['file_id']:z for z in read_csv(r.folder(before)/'predictions.csv')};q=read_csv(r.folder(after)/'predictions.csv')
  for tag in ['gained','lost']:
   candidates=sorted([z for z in q if (z['correct']=='True')!=(p[z['file_id']]['correct']=='True') and (z['correct']=='True')==(tag=='gained')],key=lambda z:z['file_id'])
   if candidates:examples.append(dict(contrast=before+'_to_'+after,type=tag,**candidates[0]))
 for name in ['fft_combined','mfcc_combined',mfcc]:
  errors=sorted([p for p in read_csv(r.folder(name)/'predictions.csv') if p['correct']=='False'],key=lambda z:z['file_id'])
  for p in errors[:2]:examples.append(dict(contrast=name,type='remaining_error',**p))
 write_json(OUT/'analysis/selected_examples.json',examples)
 # Within/between median Euclidean distances of fold-train utterance means; ratio only descriptive.
 distances=[]
 for name in ['fft_N512','fft_combined','fft_cep_2.0ms']:
  c=r.config(name);a=np.array([r.features(z['file_id'],c).mean(0) for z in r.rows]);D=squareform(pdist(a));lab=np.array([z['label_id'] for z in r.rows])
  for fold in range(5):
   idx=np.array([i for i,z in enumerate(r.rows) if r.folds[z['file_id']]!=fold]);d=D[np.ix_(idx,idx)];same=lab[idx,None]==lab[None,idx];upper=np.triu(np.ones_like(d,dtype=bool),1);within=float(np.median(d[same&upper]));between=float(np.median(d[~same&upper]));distances.append(dict(method=name,fold=fold,within_median=within,between_median=between,within_between_ratio=within/between))
 write_csv(OUT/'analysis/train_distance_diagnostics.csv',distances)
 # Only selected NEW model refit; no historical model is retrained.
 for name in [fft,mfcc]:
  if r.folder(name).is_relative_to(OLD):continue
  task='bt1' if r.config(name)['family']=='fft' else 'bt2';path=Path('models')/task/'advanced_v1'/ (name+'.pkl')
  if path.exists():continue
  c=r.config(name);aa=[r.features(row['file_id'],c) for row in r.rows];model=fft_model.fit_model(r.rows,aa,c) if task=='bt1' else mfcc_adv.fit_model(r.rows,aa,c);model.update(dsp=DSP,provenance=dict(scope='provisional all-train refit; not evaluated on training data',train_ids=[z['file_id'] for z in r.rows],selected_cv=name,guard=read_json(OUT/'guard.json')));path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(pickle.dumps(model))
 print('Final selection',fft,mfcc,flush=True)
if __name__=='__main__':main()
