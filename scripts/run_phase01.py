"""Train-only Phase01 runner. Checkpoint/resume by source+config+input hash."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/xltn_phase01_mpl')
os.environ.setdefault('NUMBA_CACHE_DIR','/private/tmp/xltn_numba')
from pathlib import Path
import argparse,csv,json,time,hashlib,resource,pickle,shutil,collections,datetime
import numpy as np
from sklearn.preprocessing import StandardScaler
from xltn.artifacts import *
from xltn.config import validate_config
from xltn.data import *
from xltn.dsp import time_features
from xltn.segmentation import segment,region_selection
from xltn.features import FeatureCache
from xltn.acoustic import fit_gmmhmm
from xltn.evaluation import prediction,export_evaluation
from xltn.visualization import review_figure,confusion_figure,save
import matplotlib.pyplot as plt

MANIFESTS={'vowels':'preflight/manifests/train_vowels.csv','words':'preflight/manifests/train_words.csv'}
NAMESPACES={'vowels':'vowel_provisional','words':'words_train'}

def protected_snapshot(root):
 result={}
 for p in (root/'preflight').rglob('*'):
  if p.is_file() and not any(a in p.parts for a in ['.venv','.mpl','__pycache__','.git']):result[str(p.relative_to(root))]=sha256(p)
 return result

def reviewed_selection(root,records,seed):
 rng=np.random.default_rng(seed);selected={}
 for data,old in [('vowels','manual_review_train.csv'),('words','manual_review_words.csv')]:
  rows=records[data];hard={r['file_id'] for r in read_csv(root/'preflight/manifests'/old)};chosen={fid:{'hard_phase00'} for fid in hard};others=[r for r in rows if r['file_id'] not in hard];order=rng.permutation(len(others));normal=[];classes=set();speakers=set()
  for idx in order:
   r=others[idx]
   if r['label_id'] not in classes and r['speaker_id'] not in speakers:normal.append(r['file_id']);classes.add(r['label_id']);speakers.add(r['speaker_id'])
   if len(normal)==5:break
  for fid in normal:chosen.setdefault(fid,set()).add('ordinary_seed42_diverse_label_speaker')
  if data=='words':
   for r in rows:
    if r['label_id'] in ['VC001','VC008','VC015','VC033','VC035','VC038','VC052','VC034'] and r['speaker_id'] in ['A','B']:chosen.setdefault(r['file_id'],set()).add('label_verification_8codes_2speakers')
  selected[data]=chosen
 return selected

def safe_region(r):return {k:v for k,v in r.items() if k not in ('indices','frame_starts','frame_ends','active','flux')}

def pilot(root,out,config,records,folds,features,metadata):
 p=config['hmm_pilot'];fold=p['fold'];summaries=[];all_health=[]
 for data,settings in [('vowels',[(13,3,1),(39,5,3)]),('words',[(39,3,1),(39,7,3)])]:
  train,val=fold_records(records[data],folds[data],fold);labels=sorted({r['label_id'] for r in train});train_ids=[r['file_id'] for r in train];val_ids=[r['file_id'] for r in val]
  # One scaler per fold, shared across all labels. Deterministic transforms only cached globally.
  scaler=StandardScaler().fit(np.vstack([features[(data,r['file_id'])] for r in train]))
  for dim,states,mixes in settings:
   name=f'{NAMESPACES[data]}_D{dim}_S{states}_M{mixes}_fold{fold}';dest=out/'pilot'/name;dest.mkdir(parents=True,exist_ok=True)
   signature=digest({'provenance':metadata['code_content_sha256'],'config':config,'manifest':metadata['manifests'][data],'fold_hash':metadata['split_hashes'][data],'D':dim,'S':states,'M':mixes,'fold':fold})
   summaryfile=dest/'summary.json'
   if summaryfile.exists():
    old=read_json(summaryfile)
    if old['signature']!=signature:raise ValueError('Pilot checkpoint mismatch; use new run-id')
    summaries.append(old);all_health.extend(read_json(dest/'model_health.json'));print('pilot resume',name,flush=True);continue
   models={};health=[];tick=time.perf_counter();peak0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
   scaled={r['file_id']:scaler.transform(features[(data,r['file_id'])])[:,:dim] for r in train+val}
   for label in labels:
    class_rows=[r for r in train if r['label_id']==label];seq=[scaled[r['file_id']] for r in class_rows];attempts=[];model=None
    for attempt in range(p['max_retries']+1):
     factor=1 if attempt==0 else p['retry_regularization_factor'];attempt_start=time.perf_counter()
     try:
      model,healthrow=fit_gmmhmm(seq,states,mixes,p,factor);healthrow['attempt']=attempt;healthrow['trial_total_seconds']=time.perf_counter()-attempt_start;attempts.append(healthrow)
      if healthrow['status']=='PASS':break
     except Exception as exc:attempts.append(dict(status='FAIL',error=f'{type(exc).__name__}: {exc}',attempt=attempt,regularization_factor=factor,trial_total_seconds=time.perf_counter()-attempt_start))
    final=attempts[-1];valid=final['status']=='PASS'
    if valid:models[label]=model
    row=dict(dataset=data,namespace=NAMESPACES[data],config_id=name,label_id=label,fold_id=fold,status=final['status'],error=final.get('error',''),training_file_ids=[r['file_id'] for r in class_rows],validation_file_ids=[r['file_id'] for r in val if r['label_id']==label],attempts=attempts)
    health.append(row);write_json(dest/'health'/f'{label}.json',row)
   training_seconds=time.perf_counter()-tick;prediction_rows=[];inference_start=time.perf_counter()
   for row in val:
    if len(models)!=len(labels):prediction_rows.append(prediction(row,[],labels,fold,name,'incomplete class model set'))
    else:
     try:prediction_rows.append(prediction(row,[models[l].score(scaled[row['file_id']])/len(scaled[row['file_id']]) for l in labels],labels,fold,name))
     except Exception as exc:prediction_rows.append(prediction(row,[],labels,fold,name,str(exc)))
   inference_seconds=time.perf_counter()-inference_start;metric=export_evaluation(dest,prediction_rows,labels);confusion_figure(dest/'confusion',metric)
   bundle=dict(models=models,scaler=scaler,config=config,dimension=dim,label_order=labels,signature=signature,training_ids=train_ids,validation_ids=val_ids);bundlefile=dest/'bundle.pkl';bundlefile.write_bytes(pickle.dumps(bundle));roundtrip=pickle.loads(bundlefile.read_bytes());roundtriperror=0.
   if len(models)==len(labels):
    for label in labels:
     a=scaled[val[0]['file_id']];roundtriperror=max(roundtriperror,abs(models[label].score(a)-roundtrip['models'][label].score(a)))
   # Separate initialization / EM / inference; ru_maxrss is process cumulative high water.
   attempts=[a for row in health for a in row['attempts']];validfinal=[row['attempts'][-1] for row in health if row['status']=='PASS'];costs=[a['fit_seconds'] for a in attempts if 'fit_seconds' in a]
   summary=dict(signature=signature,status='PASS' if len(models)==len(labels) and metric['failure_count']==0 else 'FAIL',config_id=name,dataset=data,namespace=NAMESPACES[data],fold_id=fold,dimension=dim,states=states,mixtures=mixes,train_utterances=len(train),validation_utterances=len(val),classes=len(labels),valid_models=len(models),train_file_ids=train_ids,validation_file_ids=val_ids,split_hash=metadata['split_hashes'][data],scaler_fit_ids=train_ids,scaler_scope='all classes in fold train only; D39 scaler sliced to D13 when needed',scaler_mean=scaler.mean_.tolist(),scaler_variance=scaler.var_.tolist(),metrics={k:v for k,v in metric.items() if k not in ['confusion_counts','fold_metrics']},training_total_seconds=training_seconds,fit_only_total_seconds=sum(costs),initialization_total_seconds=sum(a.get('init_seconds',0) for a in attempts),inference_seconds=inference_seconds,fit_seconds_min_median_max=[float(v) for v in np.percentile(costs,[0,50,100])] if costs else [],actual_iterations=[a['em_updates'] for a in validfinal],stopping_reasons=dict(collections.Counter(a['stopping_reason'] for a in validfinal)),support_warning_models=sum(a['support_warning'] for a in validfinal),minimum_effective_component_frames=min((a['min_effective_frames'] for a in validfinal),default=None),retry_count=sum(len(row['attempts'])-1 for row in health),rss_peak_process_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),rss_peak_before_bytes=int(peak0),memory_note='macOS ru_maxrss bytes, cumulative process high water; includes feature/cache/plots; not isolated model peak',roundtrip_max_abs_score_error=roundtriperror,official_test_status='NOT_RUN_SEALED',cross_validation_scope='one fold pilot only, not pooled five-fold CV')
   write_json(dest/'model_health.json',health);write_json(summaryfile,summary);summaries.append(summary);all_health+=health
   fig,ax=plt.subplots(figsize=(10,5))
   for row in health:
    last=row['attempts'][-1]
    if 'history' in last:ax.plot([it['em_updates'] for it in last['history']],[it['log_likelihood_per_frame'] for it in last['history']],alpha=.5,lw=.8)
   ax.set_xlabel('EM updates');ax.set_ylabel('Train data log likelihood / frame');ax.set_title(name+'; MAP + floor, no penalized objective claim');save(fig,dest/'convergence')
   print('pilot',name,summary['status'],'accuracy',metric['accuracy'],'fit',round(summary['fit_only_total_seconds'],3),'retry',summary['retry_count'],flush=True)
 write_json(out/'pilot_summary.json',summaries);write_json(out/'pilot_model_health.json',all_health);return summaries

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='configs/dsp_baseline.json');ap.add_argument('--run-id',default='phase01_v1');ap.add_argument('--skip-pilot',action='store_true');args=ap.parse_args();root=Path.cwd();config=validate_config(read_json(root/args.config));out=root/'experiments/phase01'/args.run_id;out.mkdir(parents=True,exist_ok=True)
 protection_path=out/'protected_phase00_before.json'
 if not protection_path.exists():write_json(protection_path,protected_snapshot(root))
 metadata=provenance(root,config,MANIFESTS);metadata['split_hashes']={data:sha256(root/f"preflight/manifests/proposed_{'vowel' if data=='vowels' else 'word'}_folds.csv") for data in MANIFESTS};write_json(out/'resolved_config.json',config)
 if (out/'provenance.json').exists():
  old=read_json(out/'provenance.json')
  if any(old[k]!=metadata[k] for k in ['config_sha256','code_content_sha256','manifests','split_hashes','runner_sha256']):raise ValueError('Run ID already belongs to a different code/config/input hash')
 else:write_json(out/'provenance.json',metadata)
 records={data:read_manifest(root/path,root) for data,path in MANIFESTS.items()};labels=read_word_labels(root/'preflight/downloads/words/TextLabels.docx')
 for row in records['words']:
  speaker,code,raw=parse_word_filename(row['relative_path'],labels)
  if (speaker,code,raw)!=(row['speaker_id'],row['label_id'],row['label_raw']):raise ValueError('Label join conflict '+row['file_id'])
 folds={data:load_folds(root/f"preflight/manifests/proposed_{'vowel' if data=='vowels' else 'word'}_folds.csv",rows) for data,rows in records.items()};selection=reviewed_selection(root,records,config['seed']);rows_out=[];review=[];cache_records=[];features={};runtime={};deterministic=0
 for data,rows in records.items():
  tick=time.perf_counter();cache=FeatureCache(out/'cache'/NAMESPACES[data],config,metadata['manifests'][data],metadata['code_content_sha256'])
  for row in rows:
   x,sr,notes=load_audio(root/row['relative_path'],**dict(target_sr=config['audio']['sample_rate'],allow_downmix=config['audio']['allow_downmix'],allow_resample=config['audio']['allow_resample']));measure=time_features(x,sr,config['framing']['frame_ms'],config['framing']['hop_ms']);segs={};regions={}
   for detector in ['D0','D1']:
    seg,_,_=segment(x,config,detector,data,measure);repeat,_,_=segment(x,config,detector,data,measure)
    if seg.to_dict()!=repeat.to_dict():raise ValueError('Non-deterministic detector')
    deterministic+=1;segs[detector]=seg;full_region=region_selection(x,seg,config,'full');full=cache.get(row,x,seg,full_region)
    if detector=='D0':features[(data,row['file_id'])]=full
    methods=['full','middle','D2'] if data=='vowels' else ['full']
    for regionmethod in methods:
     reg=full_region if regionmethod=='full' else region_selection(x,seg,config,regionmethod);key=f'{detector}_{regionmethod}';regions[key]=reg
     if regionmethod=='D2':
      r2=region_selection(x,seg,config,regionmethod)
      if not np.array_equal(reg['indices'],r2['indices']):raise ValueError('Non-deterministic D2')
      deterministic+=1
     matrix=full[reg['indices']]
     if not np.isfinite(matrix).all() or not len(matrix):raise ValueError('Invalid/missing feature sequence')
     rows_out.append(dict(dataset=data,namespace=NAMESPACES[data],file_id=row['file_id'],speaker_id=row['speaker_id'],label_id=row['label_id'],detector=detector,region=regionmethod,status='PASS',sample_rate=sr,n_samples=len(x),crop_start_sample=seg.start,crop_end_sample=seg.end,crop_start_s=seg.start/sr,crop_end_s=seg.end/sr,span_s=(seg.end-seg.start)/sr,high_db=seg.high_db,low_db=seg.low_db,detector_fallback=seg.fallback,region_start_sample=reg['start'],region_end_sample=reg['end'],frames=reg['n_frames'],activity_fraction=reg['active_fraction'],median_spectral_flux=reg['median_flux'],region_fallback=reg['fallback'],short_padded=measure['short_padded'],clipping_flag=float(row['clipping_ratio'])>0,fold_id=folds[data][row['file_id']]))
   if row['file_id'] in selection[data]:
    dest=out/'review'/NAMESPACES[data]/row['file_id'];dest.parent.mkdir(parents=True,exist_ok=True);review_figure(dest,row,x,sr,measure,segs,regions if data=='vowels' else {})
    review.append(dict(dataset=data,file_id=row['file_id'],speaker_id=row['speaker_id'],label_id=row['label_id'],label_raw=row['label_raw'],audio_path=row['relative_path'],audio_sha256=row['sha256'],figure_path=str(dest.with_suffix('.png').relative_to(root)),reason=';'.join(sorted(selection[data][row['file_id']])),clipping_flag=float(row['clipping_ratio'])>0,manual_speech_start_s='',manual_speech_end_s='',manual_label_verified='',reviewer='',reviewed_at='',notes=''))
   if (len(cache.records)//2)%200==0:print('processed',data,len(cache.records)//2,flush=True)
  runtime[data]=time.perf_counter()-tick;cache_records+=cache.records
 write_csv(out/'segmentation_results.csv',rows_out);write_csv(out/'cache_manifest.csv',cache_records);write_csv(out/'review/review_annotations.csv',review);write_json(out/'review/review_selection.json',{data:{fid:sorted(reason) for fid,reason in chosen.items()} for data,chosen in selection.items()});write_json(out/'data_contract.json',{'datasets':{d:{'namespace':NAMESPACES[d],'files':len(rr),'speakers':len(set(r['speaker_id'] for r in rr)),'labels':len(set(r['label_id'] for r in rr)),'manifest_sha256':metadata['manifests'][d],'fold_sha256':metadata['split_hashes'][d]} for d,rr in records.items()},'label_map':labels,'deterministic_checks':deterministic,'feature_pipeline_seconds_including_review_figures':runtime,'cache_entries':len(cache_records),'cache_hits':sum(r['hit'] for r in cache_records),'official_test_audio_reads':0,'manual_review_status':'manual_review_pending'})
 write_json(out/'segmentation_summary.json',segmentation_summary(rows_out));plot_summary(out,rows_out)
 build_review_html(root,out,review)
 if not args.skip_pilot:pilot(root,out,config,records,folds,features,metadata)
 before=read_json(protection_path);after=protected_snapshot(root);changed=[p for p,h in before.items() if after.get(p)!=h];extra=sorted(set(after)-set(before));write_json(out/'immutability_check.json',dict(status='PASS' if not changed and not extra else 'FAIL',phase00_files_checked=len(before),changed=changed,added=extra,notes='Excluded venv/.git/runtime caches; no original official-test WAV read in Phase01'))
 if changed or extra:raise ValueError('Phase00 protection failed')
 print('Phase01 executed',out,'review records',len(review),flush=True)

def segmentation_summary(rows):
 result=[]
 for data in ['vowels','words']:
  groups=sorted({(r['detector'],r['region']) for r in rows if r['dataset']==data})
  for detector,region in groups:
   rr=[r for r in rows if (r['dataset'],r['detector'],r['region'])==(data,detector,region)];result.append(dict(dataset=data,detector=detector,region=region,n_files=len(rr),span_s_median=float(np.median([r['span_s'] for r in rr])),frames_min_median_max=[float(v) for v in np.percentile([r['frames'] for r in rr],[0,50,100])],activity_fraction_median=float(np.median([r['activity_fraction'] for r in rr])),below_half_active=sum(r['activity_fraction']<.5 for r in rr),median_flux_median=float(np.median([r['median_spectral_flux'] for r in rr])),detector_fallback_files=sum(bool(r['detector_fallback']) for r in rr),region_fallback_files=sum(bool(r['region_fallback']) for r in rr),clipping_files=sum(r['clipping_flag'] for r in rr)))
 return result

def plot_summary(out,rows):
 fig,ax=plt.subplots(1,3,figsize=(14,4));choices=[('D0','middle'),('D1','middle'),('D0','D2'),('D1','D2')]
 for i,(key,label) in enumerate([('activity_fraction','Active fraction (same heuristic; proxy)'),('median_spectral_flux','Median internal spectral flux'),('frames','Selected frames')]):
  values=[[r[key] for r in rows if (r['dataset'],r['detector'],r['region'])==('vowels',*pair)] for pair in choices];ax[i].boxplot(values,tick_labels=[a+'+'+b for a,b in choices]);ax[i].tick_params(axis='x',rotation=25);ax[i].set_ylabel(label)
 save(fig,out/'figures/vowel_segmentation_proxy')
 fig,ax=plt.subplots(1,2,figsize=(10,4))
 for i,(key,label) in enumerate([('span_s','Crop span (s)'),('activity_fraction','Active fraction (proxy)')]):
  ax[i].boxplot([[r[key] for r in rows if r['dataset']=='words' and r['detector']==d] for d in ['D0','D1']],tick_labels=['D0 full','D1 full']);ax[i].set_ylabel(label)
 save(fig,out/'figures/word_segmentation_proxy')

def build_review_html(root,out,review):
 import html
 # Local relative audio links point to original train; browser serves workspace root only when user chooses.
 page=['<!doctype html><html lang="vi"><meta charset="utf-8"><title>Phase01 review package</title><style>body{font:16px sans-serif;max-width:1150px;margin:30px auto}img{width:100%}article{border-top:1px solid #bbb;padding-top:16px;margin-top:30px}audio{width:100%}</style><h1>Rà soát biên và nhãn train Phase 01</h1><p>Chưa có ground truth. Nghe và ghi onset/offset theo thời gian gốc trong review_annotations.csv; không sửa raw audio. Không xem đây là giao diện sản phẩm.</p>']
 for r in review:
  audio=os.path.relpath(root/r['audio_path'],out/'review');figure=os.path.relpath(root/r['figure_path'],out/'review');page.append(f'<article><h2>{html.escape(r["file_id"])} — {html.escape(r["label_id"])} / {html.escape(r["label_raw"])}</h2><p>{html.escape(r["reason"])}; clipping={r["clipping_flag"]}</p><audio controls preload="none" src="{html.escape(audio)}"></audio><img loading="lazy" src="{html.escape(figure)}" alt="Predicted boundaries"></article>')
 page.append('</html>');(out/'review/index.html').write_text('\n'.join(page),encoding='utf-8')
if __name__=='__main__':main()
