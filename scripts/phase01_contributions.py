"""Build paired evidence from existing segmentation outputs; no retraining."""
from pathlib import Path
import argparse,time,csv,json,copy
import numpy as np
from xltn.artifacts import *
from xltn.data import load_audio
from xltn.dsp import time_features
from xltn.segmentation import segment,region_selection
from xltn.visualization import save
import matplotlib.pyplot as plt

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--run',default='experiments/phase01/phase01_v2');args=parser.parse_args();root=Path.cwd();out=root/args.run;config=read_json(out/'resolved_config.json');rows=read_csv(out/'segmentation_results.csv');lookup={(r['dataset'],r['file_id'],r['detector'],r['region']):r for r in rows};dest=out/'contributions';dest.mkdir(exist_ok=True)
 contrasts=[('C01_D1','D0','full','D1','full',['vowels','words']),('C02_D2_on_D0','D0','middle','D0','D2',['vowels']),('C02_D2_on_D1','D1','middle','D1','D2',['vowels'])];results=[]
 for cid,bd,br,ad,ar,datasets in contrasts:
  paired=[]
  for data in datasets:
   ids=sorted({r['file_id'] for r in rows if r['dataset']==data})
   for fid in ids:
    before=lookup[(data,fid,bd,br)];after=lookup[(data,fid,ad,ar)];p=dict(dataset=data,file_id=fid,speaker_id=before['speaker_id'],fold_id=before['fold_id'],baseline=bd+'_'+br,proposed=ad+'_'+ar,detector_fallback=after['detector_fallback'],region_fallback=after['region_fallback'])
    for k in ['activity_fraction','median_spectral_flux','span_s','frames','crop_start_s','crop_end_s']:
     b=float(before[k]);a=float(after[k]);p['before_'+k]=b;p['after_'+k]=a;p['delta_'+k]=a-b
    paired.append(p)
   group=[p for p in paired if p['dataset']==data];results.append(dict(contribution_id=cid,dataset=data,n_pairs=len(group),same_ids=True,same_folds=True,same_frame_count=all(p['delta_frames']==0 for p in group),activity_delta_mean=float(np.mean([p['delta_activity_fraction'] for p in group])),activity_delta_median=float(np.median([p['delta_activity_fraction'] for p in group])),activity_improved=sum(p['delta_activity_fraction']>1e-12 for p in group),activity_worsened=sum(p['delta_activity_fraction']< -1e-12 for p in group),flux_delta_median=float(np.median([p['delta_median_spectral_flux'] for p in group])),span_delta_median_s=float(np.median([p['delta_span_s'] for p in group])),onset_changed=sum(abs(p['delta_crop_start_s'])>1e-9 for p in group),offset_changed=sum(abs(p['delta_crop_end_s'])>1e-9 for p in group),fallback_count=sum(bool(p['detector_fallback'] or p['region_fallback']) for p in group)))
  write_csv(dest/(cid+'_paired.csv'),paired)
  # Same axes across before/after within each dataset. Display every pair, including negative deltas.
  fig,axs=plt.subplots(len(datasets),2,figsize=(11,4*len(datasets)),squeeze=False)
  for i,data in enumerate(datasets):
   group=[p for p in paired if p['dataset']==data]
   for j,(k,title) in enumerate([('activity_fraction','Heuristic active fraction'),('median_spectral_flux','Median internal spectral flux')]):
    b=[p['before_'+k] for p in group];a=[p['after_'+k] for p in group];ax=axs[i,j];ax.scatter(b,a,s=12,alpha=.55);lo=min(b+a);hi=max(b+a);pad=(hi-lo)*.04 or .01;ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],'k--',lw=1);ax.set_xlim(lo-pad,hi+pad);ax.set_ylim(lo-pad,hi+pad);ax.set_aspect('equal',adjustable='box');ax.set_xlabel('Before: '+bd+'+'+br);ax.set_ylabel('After: '+ad+'+'+ar);ax.set_title(data+' — '+title+' (proxy, no GT)')
  save(fig,dest/(cid+'_before_after'))
 write_json(dest/'paired_summary.json',results)
 # One warm pass over review samples; time each stage separately, do not rerun MFCC/HMM/audit.
 benchmark=[]
 for r in read_csv(out/'review/review_annotations.csv'):
  x,sr,_=load_audio(root/r['audio_path']);start=time.perf_counter();measure=time_features(x,sr);measure_ms=(time.perf_counter()-start)*1000
  times={}
  for method in ['D0','D1']:
   start=time.perf_counter();seg,_,_=segment(x,config,method,r['dataset'],measure);times[method]=(time.perf_counter()-start)*1000
  start=time.perf_counter();d0,_,_=segment(x,config,'D0',r['dataset'],measure);mid=region_selection(x,d0,config,'middle');mid_ms=(time.perf_counter()-start)*1000
  stable_ms=None
  if r['dataset']=='vowels':
   start=time.perf_counter();stable=region_selection(x,d0,config,'D2');stable_ms=(time.perf_counter()-start)*1000
  benchmark.append(dict(dataset=r['dataset'],file_id=r['file_id'],time_features_ms=measure_ms,D0_ms=times['D0'],D1_ms=times['D1'],middle_including_D0_ms=mid_ms,D2_vowel_algorithm_ms=stable_ms if r['dataset']=='vowels' else '',note='one warm pass review subset; no IO timing; D2 not used for words'))
 write_csv(dest/'segmentation_runtime_review.csv',benchmark)
 # Diagnostic leave-one-component-out ablations on the prespecified review subset.
 # This is not parameter tuning or downstream model selection.
 ablations=[]
 for r in read_csv(out/'review/review_annotations.csv'):
  x,sr,_=load_audio(root/r['audio_path']);measure=time_features(x,sr)
  for variant in ['D1_default','without_padding','without_hysteresis','without_minimum_island_duration','without_run_filter']:
   cfg=copy.deepcopy(config)
   if variant=='without_padding':cfg['segmentation']['padding_ms']={'vowels':0,'words':0}
   if variant=='without_hysteresis':cfg['segmentation']['hysteresis_db']=0
   if variant=='without_minimum_island_duration':cfg['segmentation']['minimum_activity_ms']=30
   if variant=='without_run_filter':cfg['segmentation']['minimum_activity_ms']=30;cfg['segmentation']['min_high_frames']=1
   seg,_,_=segment(x,cfg,'D1',r['dataset'],measure);reg=region_selection(x,seg,cfg,'full');ablations.append(dict(dataset=r['dataset'],file_id=r['file_id'],variant=variant,start_s=seg.start/sr,end_s=seg.end/sr,span_s=(seg.end-seg.start)/sr,active_fraction=reg['active_fraction'],frames=reg['n_frames'],fallback=seg.fallback))
 write_csv(dest/'D1_component_ablation_review.csv',ablations)
 print(json.dumps(results,indent=2))
if __name__=='__main__':main()
