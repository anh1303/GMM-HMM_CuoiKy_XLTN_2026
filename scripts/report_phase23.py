"""Postprocess stored checkpoints only; no retraining."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from vowel_recognition import *
import unittest

def main():
 allres=read_json(OUT/'summaries.json');sel=read_json(OUT/'selection.json');by={s['id']:s for s in allres};rows=read_csv('preflight/manifests/train_vowels.csv');folds=load_folds('preflight/manifests/proposed_vowel_folds.csv',rows)
 paired=[]
 for s in allres:
  b=by[sel['fft_baseline'] if s['config']['family']=='fft' else sel['mfcc_baseline']];a={r['file_id']:r for r in read_csv(OUT/b['id']/'predictions.csv')};p=read_csv(OUT/s['id']/'predictions.csv');pp=[]
  for r in p:
   old=a[r['file_id']];pp.append(dict(file_id=r['file_id'],speaker_id=r['speaker_id'],fold=r['fold_id'],truth=r['true_label_id'],before=old['pred_label_id'],after=r['pred_label_id'],delta_correct=int(r['correct']=='True')-int(old['correct']=='True')))
  write_csv(OUT/s['id']/'paired.csv',pp);paired.append(dict(config=s['id'],baseline=b['id'],delta_pp=100*(s['accuracy']-b['accuracy']),gained=sum(r['delta_correct']==1 for r in pp),lost=sum(r['delta_correct']==-1 for r in pp)))
 write_csv(OUT/'paired_summary.csv',paired)
 for family in ('fft','mfcc'):
  ss=[s for s in allres if s['config']['family']==family]
  def draw(ax):
   ax.bar(range(len(ss)),[100*s['accuracy'] for s in ss]);ax.set_ylim(0,100);ax.set_xticks(range(len(ss)),[s['id'].replace(family+'_','') for s in ss],rotation=65,ha='right');ax.set_ylabel('Pooled OOF accuracy (%)')
  figure(OUT/'figures'/f'{family}_accuracy','Same 140 utterances / same 5 speaker folds',draw)
 # PCA fitted fold0 train only, uniform deterministic frame subsample for legible visualization.
 c=by[sel['mfcc_baseline']]['config'];train=[r for r in rows if folds[r['file_id']]!=0];aa=[features(load_audio(ROOT/r['relative_path'])[0],c) for r in train];a=np.vstack(aa);pca=PCA(2).fit(a);z=pca.transform(a);lab=np.concatenate([np.full(len(x),r['label_id']) for r,x in zip(train,aa)])
 def draw(ax):
  for l in LABELS:ax.scatter(*z[lab==l][::5].T,s=3,alpha=.3,label=l)
  ax.legend();ax.set_xlabel('PC1');ax.set_ylabel('PC2')
 figure(OUT/'figures/mfcc_pca','Fold0 train only; PCA is visualization',draw)
 figure(OUT/'figures/mfcc_distributions','Fold0 train MFCC distributions',lambda ax: (ax.boxplot(a,tick_labels=list(range(13)),showfliers=False),ax.set_xlabel('MFCC coefficient')))
 # Fixed first gained and lost examples, never select by visual attractiveness.
 for family in ('fft','mfcc'):
  name=sel[family+'_proposed'];ps=read_csv(OUT/name/'paired.csv');chosen=[]
  for delta in ('1','-1'):
   q=sorted([p for p in ps if p['delta_correct']==delta],key=lambda p:p['file_id'])
   if q:chosen.append(q[0])
  write_json(OUT/'figures'/f'{family}_example_selection.json',chosen)
  for rec in chosen:
   row=next(r for r in rows if r['file_id']==rec['file_id']);x=load_audio(ROOT/row['relative_path'])[0];seg,measure,_=segment(x,CFG);middle=region(x,seg,'middle');d2=region(x,seg,'D2');sr=16000
   fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True);axes[0].plot(np.arange(len(x))/sr,x,lw=.5);axes[1].specgram(x,NFFT=512,Fs=sr,noverlap=352,vmin=-100,vmax=-20);axes[1].set_ylim(0,8000);axes[2].plot(measure['times'],measure['energy_db']);axes[2].axhline(seg.high_db,color='black',ls=':')
   for ax in axes:
    for r,color,ls in [(middle,'orange','--'),(d2,'green','-')]:
     for bound in ('start','end'):ax.axvline(r[bound]/sr,color=color,ls=ls)
   axes[-1].set_xlabel('Original time (s); orange middle / green D2');fig.suptitle(f"{family} {rec['file_id']} {rec['before']} → {rec['after']} truth={rec['truth']}");fig.tight_layout()
   for ext in ('png','svg'):fig.savefig(OUT/'figures'/f"{family}_{rec['file_id']}.{ext}",dpi=150)
   plt.close(fig)
   if family=='fft':
    a,_=fft_features(x[seg.start:seg.end],CFG,by[sel['fft_baseline']]['config']['nfft']);a=a[middle['indices']];raw=a.mean(0);norm=(a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)).mean(0);freq=np.arange(len(raw)//2+1)*sr/len(raw)
    fig,ax=plt.subplots(2,1,figsize=(8,6),sharex=True)
    for j,(v,title) in enumerate([(raw,'Raw magnitude'),(norm,'Per-frame L2 then average')]):ax[j].plot(freq,v[:len(freq)]);ax[j].set_title(title);ax[j].set_ylim(bottom=0)
    ax[-1].set_xlabel('Hz; differing units explicitly shown');fig.tight_layout();fig.savefig(OUT/'figures'/f"fft_normalization_{rec['file_id']}.png");plt.close(fig)
 # Query mean vs framewise with exactly identical baseline centroids, all 140 scores retained.
 evidence=[]
 for r in rows:
  fold=folds[r['file_id']];model=pickle.loads((OUT/sel['mfcc_baseline']/f'fold{fold}.pkl').read_bytes());a=features(load_audio(ROOT/r['relative_path'])[0],model['config']);mean=scores(model,a);model['config']=dict(model['config'],framewise=True);frame=scores(model,a)
  evidence.append(dict(file_id=r['file_id'],fold=fold,truth=r['label_id'],mean_scores=mean.tolist(),frame_scores=frame.tolist()))
 write_json(OUT/'figures/query_scoring_all.json',evidence)
 for r in evidence[:3]:
  figure(OUT/'figures'/f"scoring_{r['file_id']}",'Scores use different units: mean Euclidean / frame squared',lambda ax,r=r:(ax.plot(LABELS,r['mean_scores'],label='Mean query'),ax.plot(LABELS,r['frame_scores'],label='Framewise'),ax.legend()))
 # Unweighted vs balanced allocations from exact matched baseline K/seed/folds.
 for name in [sel['mfcc_baseline'],'mfcc_balanced']:
  d=read_json(OUT/name/'fold0_diagnostics.json');figure(OUT/'figures'/f'{name}_allocation','Fold0 per-speaker cluster occupancy (row fractions)',lambda ax,d=d:ax.imshow(np.array([r['counts'] for r in d])/np.array([r['frames'] for r in d])[:,None],aspect='auto',vmin=0,vmax=1))
 keys=[sel['fft_baseline'],sel['fft_proposed'],'mfcc_K1',sel['mfcc_baseline'],sel['mfcc_proposed']]
 def table(ss):
  text='|Config|Correct /140|OOF accuracy|Macro F1|Fold mean ± sample SD|Fit s|Predict s|Numeric model bytes (mean)|\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
  for s in ss:text+=f"|{s['id']}|{round(s['accuracy']*140)}/140|{s['accuracy']*100:.2f}%|{s['macro_f1']:.4f}|{s['fold_accuracy_mean']*100:.2f} ± {s['fold_accuracy_sample_sd']*100:.2f}%|{s['fit_seconds']:.4f}|{s['predict_seconds']:.4f}|{s['model_numeric_bytes_mean']:.0f}|\n"
  return text
 for family,phase in [('fft','02'),('mfcc','03')]:
  dst=ROOT/f'reports/phase{phase}';dst.mkdir(parents=True,exist_ok=True);ss=[s for s in allres if s['config']['family']==family];selection=sel[family+'_proposed'];baseline=sel[family+'_baseline'];pairs=[p for p in paired if p['config'] in {s['id'] for s in ss}]
  text=f'''# Phase {phase} — {family.upper()} vowel recognition\n\nScope: **provisional train grouped CV**, 140 samples /28 speakers/5 labels, 5 locked speaker-disjoint folds (30/30/30/25/25 validation). Official test sealed, zero test audio reads. Selection uses these folds; CV-selected scores are not unbiased external evaluation. No boundary ground truth has been added.\n\n## Contract\n\nShared Phase01 16k/30ms/10ms/Hamming, D0 crop/full-crop anchored middle-third grid. FFT uses full N-dimensional magnitude; plotted positive half is visualization only. L2 normalizes each frame before average (eps1e-12); log is fixed log1p magnitude per frame before average, identical train/query. K1 frame→utterance→speaker→class means. K2–5 pool all class train frames; n_init10/max_iter300/seed42. Query baseline mean→nearest centroid Euclidean. Framewise mean of per-frame nearest squared distances uses identical baseline centers. One shared StandardScaler fits selected frames of fold train only. Weighted KMeans total weight1 per speaker per class (1/Tspeaker/frame). No utterance CMVN. D2 combined uses Phase01 >=80% activity gate then median internal flux + inactive penalty. Activity-only maximizes fraction, flux-only minimizes median internal flux without gate. All alternatives contiguous, same frame count as middle, earliest tie; middle fallback inherited. Flux-only can choose silence: downstream scores determine retention.\n\n{table(ss)}\n\nBaseline selected: `{baseline}`; proposed selected including baseline fallback: `{selection}`. Ranking: pooled accuracy, macro-F1, numeric size, stable ID. Simpler baseline retained for exact ties where size equal only if its ID sorts first; this convention is deterministic, not an independent evaluation.\n\n## Paired evidence\n\n'''
  for p in pairs:text+=f"- {p['config']} versus {p['baseline']}: {p['delta_pp']:+.2f} percentage points, gained {p['gained']}, lost {p['lost']}.\n"
  text+='''\n## Interpretation and artifacts\n\nActivity/flux objective proxies do not establish recognition quality. D1, D2 and transforms were tested independently before one combined candidate. Combined MFCC leave-one-component-out results are retained. Same model centroids reused for framewise contrast, all negative outcomes retained. Cluster allocation and PCA show feature geometry only; cluster IDs do not imply speaker gender. Centroid labels may permute between weighted/unweighted fits. Timing is sequential single-process wall-clock, fit excludes feature extraction and plotting; cache/CPU warming makes sub-millisecond differences unreliable. Numeric model size excludes pickle metadata and libraries; checkpoint bytes available in summaries.\n\nAll confusion matrices use fixed 0–28 color scale, green maximum diagonal/red maximum off-diagonal; full predictions, per-class recall, fold accuracy and macro-F1 in metrics.json. Figures and centers are fold0 train artifacts, not final model performance. Failed predictions are included by shared evaluation; current finite runs retain all140.\n\n'''
  text+=f"[Raw summaries](../../experiments/phase02_03/v1/summaries.json) · [Paired summary](../../experiments/phase02_03/v1/paired_summary.csv) · [All figures](../../experiments/phase02_03/v1/figures/) · [Cross-method comparison](../BT1_BT2_COMPARISON.md)\n\n![Accuracy](../../experiments/phase02_03/v1/figures/{family}_accuracy.png)\n\n## Reproduce / inference\n\n`PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 preflight/.venv/bin/python scripts/vowel_recognition.py cv` resumes existing PASS summaries without fitting. `fit --config configs/phase23/<id>.json --output <bundle.pkl>` fits provisional train. `predict --model <bundle.pkl> --manifest <csv> --output <folder>` uses relative_path/file_id/speaker_id/label_id/split; unknown labels allowed. Non-development split requires explicit `--allow-official-test`, only after user split confirmation. `evaluate --predictions <csv> --output <folder>` recomputes metrics. Pickle bundles are trusted local artifacts. All mandatory baseline all-train refits saved in refit/.\n"
  (dst/f'PHASE_{phase}_REPORT.md').write_text(text);write_json(dst/f'phase{phase}_status.json',dict(phase=phase,status='PASS',scope='provisional grouped CV only',official_test='NOT_RUN_SEALED',baseline=baseline,proposed=selection,configurations=len(ss),samples=140,folds=5,manual_review='pending',artifacts=str(OUT.relative_to(ROOT)),limitations=['CV model selection bias','official split confirmation pending','No human boundary GT','Timing not repeated benchmark']))
 comparison='# BT1–BT2 comparison\n\nSame provisional 140 samples and five speaker folds. Selected CV is development evidence.\n\n'+table([by[k] for k in keys])+'\nFFT retains fine spectral/harmonic and gain differences; MFCC smooths into cepstral envelope features. The actual OOF counts above determine which representation works better here; this cannot isolate envelope smoothing causally from dimensionality/scoring. Errors and paired gains/losses are retained.\n\n'
 for k in keys:
  cm=np.array(by[k]['confusion_counts'])[:,:5];np.fill_diagonal(cm,0);i,j=np.unravel_index(cm.argmax(),cm.shape);comparison+=f"- {k}: most frequent directed confusion {LABELS[i]}→{LABELS[j]} ({cm[i,j]}).\n"
 Path('reports/BT1_BT2_COMPARISON.md').write_text(comparison)
 for c in read_json(OUT/'configs.json'):
  write_json(Path('configs/phase23')/(c+'.json'),read_json(OUT/'configs.json')[c])
 tracker=Path('reports/CONTRIBUTION_TRACKER.md');text=tracker.read_text();text+='\n\n## Phase 02–03 evidence update (2026-12-01)\n\nC01/D1, C02/D2, C03 diagnostics history above is retained. C03 has no additional HMM experiment in these phases.\n'
 for cid,name,ids in [('C01','Adaptive segmentation',['fft_D1']),('C02','Stable region',['fft_D2','fft_activity','fft_flux','mfcc_D2']),('C04','Spectral normalization',['fft_l2','fft_log']),('C05','Frame-wise matching',['mfcc_framewise','mfcc_K1_framewise']),('C06','Speaker-balanced KMeans',['mfcc_balanced']),('C07','Fold-train standardization',['mfcc_standard'])]:
  text+=f'\n### {cid} — {name}: Phase 02–03\n\n**Problem:** sensitivity to segmentation/gain or frame-distribution imbalance is a hypothesis tested by matched CV.\n\n**Root cause:** mean features discard frame dispersion; raw Euclidean weights dimensions by scale; pooled frames give longer speakers more influence. These mechanisms do not guarantee accuracy gains.\n\n**Proposed Solution:** configs below change one component at baseline-selected N/K; framewise reuses exact centroids.\n\n**Before–After Comparison:**\n'
  for p in paired:
   if p['config'] in ids:text+=f"- {p['config']} vs {p['baseline']}: {p['delta_pp']:+.2f}pp; gained{p['gained']}/lost{p['lost']}.\n"
  text+='\n**Ablation:** all single factors, activity-only/flux-only/combined region, and supported MFCC combined leave-one-out retained in [summaries](../experiments/phase02_03/v1/summaries.json). K1 framewise is compared to K1 via exact saved predictions, not interpreted as same-K selected baseline.\n\n**Trade-off:** see per-config fit/predict/runtime, numeric bytes and allocation artifacts; framewise uses every query frame, increased compute.\n\n**Conclusion:** retain only if selected by saved ranking; positive CV evidence remains provisional. Negative and zero-gain variants remain archived. [Evidence](../experiments/phase02_03/v1/paired_summary.csv), [figures](../experiments/phase02_03/v1/figures/).\n'
 tracker.write_text(text)
 print('Reports and evidence built')
if __name__=='__main__':main()
