"""BT1/BT2 CV, fit, predict and evaluate. Official test is not accessed by CV."""
from pathlib import Path
import sys,argparse,time,pickle,zipfile,xml.etree.ElementTree as ET
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from xltn.artifacts import *
from xltn.data import read_manifest,load_folds,load_audio
from xltn.features import fft_features,extract
from xltn.segmentation import segment,region_selection
from xltn.evaluation import prediction,export_evaluation
ROOT=Path.cwd();OUT=ROOT/'experiments/phase02_03/v1';CFG=read_json(ROOT/'configs/dsp_baseline.json');LABELS=['a','e','i','o','u']
def region(x,seg,kind):
 r=region_selection(x,seg,CFG,'middle' if kind in ('activity','flux') else kind)
 if kind in ('activity','flux'):
  n=r['n_frames'];opts=[]
  for i in range(len(r['frame_starts'])-n+1):
   score=-r['active'][i:i+n].mean() if kind=='activity' else np.median(r['flux'][i+1:i+n]) if n>1 else 0
   opts.append((score,i))
  i=min(opts)[1];r['indices']=np.arange(i,i+n);r['start']=int(r['frame_starts'][i]);r['end']=int(r['frame_ends'][i+n-1])
 return r

def features(x,c,mfcc_full=None):
 s,_,_=segment(x,CFG,c.get('detector','D0'));r=region(x,s,c.get('region','middle'))
 if c['family']=='fft':
  a,_=fft_features(x[s.start:s.end],CFG,c['nfft'])
  if c.get('transform')=='l2':a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
  if c.get('transform')=='log':a=np.log1p(a)
 else:a=mfcc_full if mfcc_full is not None else extract(x[s.start:s.end],CFG)[0]
 return a[r['indices'],:13] if c['family']=='mfcc' else a[r['indices']]

def fit_model(rows,arrays,c):
 scaler=StandardScaler().fit(np.vstack(arrays)) if c.get('standardize') else None
 aa=[scaler.transform(a) if scaler else a for a in arrays];centers=[];diagnostics=[]
 for lab in LABELS:
  ids=[i for i,r in enumerate(rows) if r['label_id']==lab];a=np.vstack([aa[i] for i in ids]);k=c.get('k',1)
  if k==1:
   speakers=sorted({rows[i]['speaker_id'] for i in ids});mu=np.mean([np.mean([aa[i].mean(0) for i in ids if rows[i]['speaker_id']==s],axis=0) for s in speakers],axis=0)[None,:];assign=np.zeros(len(a),int);inertia=float(((a-mu)**2).sum())
  else:
   totals={s:sum(len(aa[i]) for i in ids if rows[i]['speaker_id']==s) for s in {rows[i]['speaker_id'] for i in ids}}
   weights=np.concatenate([np.full(len(aa[i]),1/totals[rows[i]['speaker_id']]) for i in ids]) if c.get('balanced') else None
   km=KMeans(n_clusters=k,n_init=10,max_iter=300,random_state=42).fit(a,sample_weight=weights);mu=km.cluster_centers_;assign=km.labels_;inertia=float(km.inertia_)
  centers.append(mu);offset=0
  for i in ids:
   counts=np.bincount(assign[offset:offset+len(aa[i])],minlength=k);offset+=len(aa[i]);diagnostics.append(dict(label=lab,speaker=rows[i]['speaker_id'],file_id=rows[i]['file_id'],counts=counts.tolist(),frames=len(aa[i]),inertia=inertia))
 return dict(config=c,centers=np.array(centers),scaler=scaler,labels=LABELS,diagnostics=diagnostics,train_ids=[r['file_id'] for r in rows],scaler_fit_ids=[r['file_id'] for r in rows] if scaler else [])

def scores(model,a):
 if model['scaler'] is not None:a=model['scaler'].transform(a)
 mu=model['centers']
 if model['config'].get('framewise'):return -np.mean(np.min(np.sum((a[:,None,None,:]-mu[None,:,:,:])**2,axis=-1),axis=2),axis=0)
 return -np.min(np.sqrt(np.sum((a.mean(0)[None,None,:]-mu)**2,axis=-1)),axis=1)

def figure(path,title,draw):
 fig,ax=plt.subplots(figsize=(8,4));draw(ax);ax.set_title(title);fig.tight_layout();path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 for ext in ('png','svg'):fig.savefig(path.with_suffix('.'+ext),dpi=150)
 plt.close(fig)
def conf(path,m):
 a=np.array(m['confusion_counts'])[:,:5]
 def draw(ax):
  ax.imshow(a,vmin=0,vmax=28,cmap='Blues');ax.set_xticks(range(5),LABELS);ax.set_yticks(range(5),LABELS);ax.set_xlabel('Predicted');ax.set_ylabel('True')
  for i in range(5):
   for j in range(5):ax.text(j,i,str(a[i,j]),ha='center',va='center')
  diag=np.diag(a);off=a.copy();np.fill_diagonal(off,-1)
  from matplotlib.patches import Rectangle
  for i,j,color in [(int(diag.argmax()),int(diag.argmax()),'green'),(*np.unravel_index(off.argmax(),off.shape),'red')]:ax.add_patch(Rectangle((j-.48,i-.48),.96,.96,fill=False,edgecolor=color,lw=2))
 figure(path,'Provisional grouped OOF counts',draw)

def run_cv():
 OUT.mkdir(parents=True,exist_ok=True);rows=read_manifest(ROOT/'preflight/manifests/train_vowels.csv',ROOT);folds=load_folds(ROOT/'preflight/manifests/proposed_vowel_folds.csv',rows)
 inputs={str(p):sha256(p) for p in [ROOT/'configs/dsp_baseline.json',ROOT/'preflight/manifests/train_vowels.csv',ROOT/'preflight/manifests/proposed_vowel_folds.csv',Path(__file__)]};guard=dict(inputs=inputs,source=source_hash())
 if (OUT/'guard.json').exists() and read_json(OUT/'guard.json')!=guard:raise ValueError('Changed source/input; use a fresh run directory')
 write_json(OUT/'guard.json',guard);write_json(OUT/'provenance.json',dict(**guard,environment=environment(),scope='provisional train grouped CV; selected CV is not unbiased external evaluation',official_test_audio_reads=0,config=CFG))
 audio={r['file_id']:load_audio(ROOT/r['relative_path'])[0] for r in rows};cache={}
 old=read_csv(ROOT/'experiments/phase01/phase01_v2/cache_manifest.csv');lookup={(r['file_id'],r['method']):r for r in old}
 results=[];configs={};features_by={}
 def execute(name,c,reuse=None):
  configs[name]=c;folder=OUT/name
  if (folder/'summary.json').exists():
   s=read_json(folder/'summary.json');results.append(s);return s
  started=time.perf_counter();arrays=[]
  for r in rows:
   fid=r['file_id'];key=digest(c)
   if (fid,key) not in cache:
    full=None
    if c['family']=='mfcc':
     with np.load(ROOT/lookup[(fid,c.get('detector','D0'))]['path']) as z:full=z['mfcc39']
    cache[(fid,key)]=features(audio[fid],c,full)
   arrays.append(cache[(fid,key)])
  feature_s=time.perf_counter()-started;pred=[];fit_s=0.;predict_s=0.;size=0
  for fold in range(5):
   tr=[i for i,r in enumerate(rows) if folds[r['file_id']]!=fold];va=[i for i,r in enumerate(rows) if folds[r['file_id']]==fold];t=time.perf_counter()
   if reuse:
    model=pickle.loads((OUT/reuse/f'fold{fold}.pkl').read_bytes());model['config']=c
   else:model=fit_model([rows[i] for i in tr],[arrays[i] for i in tr],c)
   fit_s+=time.perf_counter()-t;model.update(provenance=guard,fold=fold);blob=pickle.dumps(model);folder.mkdir(parents=True,exist_ok=True);(folder/f'fold{fold}.pkl').write_bytes(blob);size+=model['centers'].nbytes+(model['scaler'].mean_.nbytes*2 if model['scaler'] is not None else 0)
   write_json(folder/f'fold{fold}_diagnostics.json',model['diagnostics']);np.savez_compressed(folder/f'fold{fold}_centers.npz',centers=model['centers'])
   t=time.perf_counter()
   for i in va:pred.append(prediction(rows[i],scores(model,arrays[i]),LABELS,fold,name))
   predict_s+=time.perf_counter()-t
  m=export_evaluation(folder,pred,LABELS);s=dict(id=name,config=c,**m,fit_seconds=fit_s,predict_seconds=predict_s,feature_seconds=feature_s,model_numeric_bytes_mean=size/5,checkpoint_bytes=sum(p.stat().st_size for p in folder.glob('*.pkl')),centroid_reuse=reuse);write_json(folder/'summary.json',s);conf(folder/'confusion',m);results.append(s);print(name,round(m['accuracy']*100,2),flush=True)
  model=pickle.loads((folder/'fold0.pkl').read_bytes());mu=model['centers']
  def draw(ax):
   for lab,a in zip(LABELS,mu):
    for j,v in enumerate(a):ax.plot(np.arange(len(v)//2+1)*16000/len(v) if c['family']=='fft' else np.arange(13),v[:len(v)//2+1] if c['family']=='fft' else v,label=f'{lab}:{j}')
   ax.set_xlabel('Hz (positive half for display; classifier uses full FFT)' if c['family']=='fft' else 'MFCC coefficient');ax.legend(ncol=5,fontsize=7)
  figure(folder/'centers','Fold 0 train templates / centroids',draw);return s
 def best(items):return sorted(items,key=lambda s:(-s['accuracy'],-s['macro_f1'],s['model_numeric_bytes_mean'],s['id']))[0]
 fft=[execute(f'fft_N{n}',dict(family='fft',nfft=n)) for n in (512,1024,2048)];fb=best(fft);base=fb['config']
 variants=[('D1',dict(detector='D1')),('D2',dict(region='D2')),('activity',dict(region='activity')),('flux',dict(region='flux')),('l2',dict(transform='l2')),('log',dict(transform='log'))]
 ff=[execute('fft_'+name,dict(base,**v)) for name,v in variants];positive=[s for s in ff if s['accuracy']>fb['accuracy'] and s['id'] not in ('fft_activity','fft_flux')];combo=dict(base)
 # One detector, one region, one transform, chosen from single-factor positive evidence.
 for key in ('detector','region','transform'):
  choices=[s for s in positive if key in s['config']]
  if choices:combo[key]=best(choices)['config'][key]
 if combo!=base:ff.append(execute('fft_combined',combo))
 mb=[execute(f'mfcc_K{k}',dict(family='mfcc',k=k)) for k in range(1,6)];b=best(mb[1:]);bc=b['config']
 mm=[execute('mfcc_D2',dict(bc,region='D2')),execute('mfcc_standard',dict(bc,standardize=True)),execute('mfcc_framewise',dict(bc,framewise=True),b['id']),execute('mfcc_balanced',dict(bc,balanced=True)),execute('mfcc_K1_framewise',dict(mb[0]['config'],framewise=True),'mfcc_K1')]
 combo=dict(bc)
 for s,key in zip(mm[:4],['region','standardize','framewise','balanced']):
  if s['accuracy']>b['accuracy']:combo[key]=s['config'][key]
 if combo!=bc:
  comb=execute('mfcc_combined',combo);mm.append(comb)
  for key in set(combo)-set(bc):
   ab=dict(combo);ab.pop(key);mm.append(execute('mfcc_combined_without_'+key,ab))
 write_json(OUT/'summaries.json',results);write_json(OUT/'configs.json',configs)
 # Final provisional all-train bundles; never used to score these training samples as evaluation.
 for s in fft+mb+[best([fb]+ff),best([b]+mm)]:
  p=OUT/'refit'/ (s['id']+'.pkl')
  if p.exists():continue
  c=s['config'];aa=[features(audio[r['file_id']],c) for r in rows];model=fit_model(rows,aa,c);model.update(provenance=guard,scope='provisional all train refit; no official inference');p.parent.mkdir(exist_ok=True);p.write_bytes(pickle.dumps(model))
 write_json(OUT/'selection.json',dict(fft_baseline=fb['id'],fft_proposed=best([fb]+ff)['id'],mfcc_baseline=b['id'],mfcc_proposed=best([b]+mm)['id'],rule='pooled accuracy, macro F1, smaller numeric model, stable ID tie'))

def main():
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True);sub.add_parser('cv');f=sub.add_parser('fit');f.add_argument('--config',required=True);f.add_argument('--output',required=True);q=sub.add_parser('predict');q.add_argument('--model',required=True);q.add_argument('--manifest',required=True);q.add_argument('--output',required=True);q.add_argument('--allow-official-test',action='store_true');e=sub.add_parser('evaluate');e.add_argument('--predictions',required=True);e.add_argument('--output',required=True);a=p.parse_args()
 if a.command=='cv':run_cv()
 elif a.command=='evaluate':export_evaluation(a.output,read_csv(a.predictions),LABELS)
 elif a.command=='fit':
  c=read_json(a.config);rows=read_manifest('preflight/manifests/train_vowels.csv',ROOT);model=fit_model(rows,[features(load_audio(ROOT/r['relative_path'])[0],c) for r in rows],c);Path(a.output).write_bytes(pickle.dumps(model))
 else:
  rows=read_csv(a.manifest)
  if any(r.get('split') not in ('train','validation') for r in rows) and not a.allow_official_test:raise ValueError('Explicit --allow-official-test required for non-development input')
  model=pickle.loads(Path(a.model).read_bytes());out=[]
  for r in rows:
   try:out.append(prediction(r,scores(model,features(load_audio(ROOT/r['relative_path'])[0],model['config'])),LABELS,-1,'inference'))
   except Exception as exc:out.append(prediction(r,[],LABELS,-1,'inference',str(exc)))
  export_evaluation(a.output,out,LABELS)
if __name__=='__main__':main()
