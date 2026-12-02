"""One approved inference engine for run scripts, notebooks and explicit evaluation."""
from pathlib import Path
import pickle,time
import numpy as np
from xltn.artifacts import read_json,read_csv,write_json,sha256,digest
from xltn.data import load_audio,load_folds
from xltn.evaluation import prediction,aggregate_folds
from xltn.segmentation import region_selection
from xltn.vowels import frontend

ROOT=Path(__file__).resolve().parents[3];LABELS=list('aeiou')
OFFICIAL=ROOT/'Data/Dataset_vowels/NguyenAmKiemThu-16k'
def registry(c=None):return read_json(ROOT/(c or {}).get('registry','configs/final/delivery_registry.json'))
def dataset(c=None):return read_csv(ROOT/registry(c)['manifest'])
def dsp(c=None):return read_json(ROOT/registry(c)['dsp'])

def load_config(task='bt1',overrides=None):
    c=read_json(ROOT/'configs/final/run_defaults.json');c['task']=task
    c.update({k:v for k,v in (overrides or {}).items() if v is not None})
    if c['task'] not in ['bt1','bt2']:raise ValueError('Chỉ có bt1 hoặc bt2')
    if c['mode'] not in ['baseline','improved','compare']:raise ValueError('MODE: baseline / improved / compare')
    if c['baseline_fft_nfft'] not in [512,1024,2048] or c['baseline_mfcc_k'] not in [1,2,3,4,5]:raise ValueError('NFFT/K không có checkpoint tương thích')
    if c['gain']<=0 or not np.isfinite(c['gain']):raise ValueError('GAIN phải hữu hạn và dương')
    if not np.isfinite(c['snr_db']):raise ValueError('SNR_DB không hữu hạn')
    if c.get('true_label') is not None and c['true_label'] not in LABELS:raise ValueError('TRUE_LABEL phải là a/e/i/o/u hoặc None')
    reg=registry(c)
    if sha256(ROOT/reg['manifest'])!=reg['manifest_sha256'] or sha256(ROOT/reg['folds'])!=reg['folds_sha256']:raise ValueError('Manifest/fold đã đổi')
    if reg.get('dsp_sha256') and sha256(ROOT/reg['dsp'])!=reg['dsp_sha256']:raise ValueError('Model-bound DSP contract đã đổi')
    if reg.get('frontend_spec_sha256') and sha256(ROOT/reg['frontend_spec'])!=reg['frontend_spec_sha256']:raise ValueError('Model-bound Histogram specification đã đổi')
    for p,h in reg.get('implementation_sha256',{}).items():
        if sha256(ROOT/p)!=h:raise ValueError('Implementation khác bản đã xác minh: '+p)
    return c

def method_ids(c):
    base=f"baseline_fft_{c['baseline_fft_nfft']}" if c['task']=='bt1' else f"baseline_mfcc_{c['baseline_mfcc_k']}"
    final=registry(c)['final'][c['task']]
    return [base] if c['mode']=='baseline' else [final] if c['mode']=='improved' else [base,final]

def historical_folder(method,c=None):return ROOT/Path(registry(c)['methods'][method]['predictions']).parent
def saved_predictions(method,c=None):
    entry=registry(c)['methods'][method];official=(c or {}).get('result_set','official')=='official'
    rows=read_csv(ROOT/entry['official_predictions' if official else 'predictions'])
    if len({r['file_id'] for r in rows})!=len(rows):raise ValueError('Duplicate prediction IDs')
    return rows
def summary(method,c=None):
    entry=registry(c)['methods'][method];key='official_metrics' if (c or {}).get('result_set','official')=='official' else 'metrics'
    m=aggregate_folds(saved_predictions(method,c),LABELS);saved=read_json(ROOT/entry[key])
    if abs(m['accuracy']-saved['accuracy'])>1e-12 or abs(m['macro_f1']-saved['macro_f1'])>1e-12:raise ValueError('Metrics không khớp saved predictions')
    return m
def aligned(before,after,c=None):
    a={r['file_id']:r for r in saved_predictions(before,c)};b={r['file_id']:r for r in saved_predictions(after,c)}
    if set(a)!=set(b):raise ValueError('Prediction mẫu số khác nhau')
    for fid in a:
        if a[fid]['true_label_id']!=b[fid]['true_label_id'] or str(a[fid]['fold_id'])!=str(b[fid]['fold_id']):raise ValueError('Label/fold alignment mismatch')
    return a,b
def examples(before,after,c=None):
    a,b=aligned(before,after,c);good=lambda r:r['true_label_id']==r['pred_label_id'] and r['status']=='PASS'
    predicates={'gained':lambda f:not good(a[f]) and good(b[f]),'lost':lambda f:good(a[f]) and not good(b[f]),'failure':lambda f:not good(b[f]),'success':lambda f:good(b[f])}
    return {kind:next((f for f in sorted(a) if test(f)),None) for kind,test in predicates.items()}

def guard_audio(path,official_authorized=None,split_confirmed=None,split=None):
    p=Path(path);p=p if p.is_absolute() else ROOT/p;p=p.resolve()
    if official_authorized is None:official_authorized=registry().get('official_authorized',False)
    if split_confirmed is None:split_confirmed=registry().get('official_authorized',False)
    if (p.is_relative_to(OFFICIAL.resolve()) or split not in (None,'train','validation')) and not (official_authorized and split_confirmed):
        raise ValueError('Official test bị khóa trước audio I/O; cần quyền riêng và xác nhận split')
    return p

def prepare_input(c):
    rows=dataset(c);folds=load_folds(ROOT/registry(c)['folds'],rows)
    pool=rows+(read_csv(ROOT/registry(c)['test_manifest']) if registry(c).get('official_authorized') else [])
    if c['audio_path'] is None:
        base=f"baseline_fft_{c['baseline_fft_nfft']}" if c['task']=='bt1' else f"baseline_mfcc_{c['baseline_mfcc_k']}"
        active_pool=pool[len(rows):] if c.get('result_set')=='official' else rows
        fid=examples(base,registry(c)['final'][c['task']],c)['gained'] or active_pool[0]['file_id']
        path=next(r['relative_path'] for r in active_pool if r['file_id']==fid)
    else:path=c['audio_path']
    p=guard_audio(path);row=next((r for r in pool if (ROOT/r['relative_path']).resolve()==p),None)
    if row and sha256(p)!=row['sha256']:raise ValueError('WAV thuộc manifest đã bị thay đổi')
    if row and c.get('true_label') is not None and row['label_id']!=c['true_label']:raise ValueError('TRUE_LABEL xung đột với manifest')
    clean,sr,_=load_audio(p);truth=row['label_id'] if row else (c.get('true_label') or '')
    fold=folds.get(row['file_id']) if row else None;entry=registry(c)['methods'][registry(c)['final'][c['task']]]
    slot=entry['folds'][str(fold)] if fold is not None else entry['all_train']
    segment,_,_=frontend.detect(clean,dsp(c),'H1',slot['detector_spec']);x=clean*c['gain']
    if c['add_noise']:
        noise=np.random.default_rng(c['noise_seed']).normal(size=len(x));power=np.mean(x[segment.start:segment.end]**2)
        noise*=np.sqrt(power/(max(np.mean(noise[segment.start:segment.end]**2),1e-20)*10**(c['snr_db']/10)));x=x+noise
    return dict(path=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),clean=clean,audio=x,sr=sr,fold=fold,
        known_train=fold is not None,row=row or dict(file_id=p.stem,speaker_id='UNKNOWN',label_id=truth,relative_path=str(p),split='validation'),
        truth=truth,peak=float(abs(x).max()),noise_reference='clean H1 crop for this query; no hard clipping')

def load_model(c,method,inp=None,all_train=False):
    entry=registry(c)['methods'][method];fold=inp.get('fold') if inp is not None and not all_train else None
    slot=entry['folds'][str(fold)] if fold is not None else entry['all_train'];p=ROOT/slot['path']
    if sha256(p)!=slot['sha256']:raise ValueError('Checkpoint hash mismatch: '+str(p))
    m=pickle.loads(p.read_bytes());config=entry['config'];expected=(5,config.get('k',1),config.get('nfft',13))
    if m['config']!=config or m['labels']!=LABELS or m['centers'].shape!=expected:raise ValueError('Model/config/shape mismatch')
    folds=load_folds(ROOT/registry(c)['folds'],dataset(c));ids={r['file_id'] for r in dataset(c) if fold is None or folds[r['file_id']]!=fold}
    if set(m['train_ids'])!=ids or (m['scaler_fit_ids'] and set(m['scaler_fit_ids'])!=ids):raise ValueError('Train/scaler scope mismatch')
    if inp and fold is not None and inp['row']['file_id'] in set(m['train_ids']):raise ValueError('Query leaked into training')
    return m,dict(method=method,path=slot['path'],fold=fold,scope=f'held-out speaker fold {fold}' if fold is not None else 'all development train',detector_spec=slot['detector_spec'])

def feature(x,model,meta,c):return frontend.features(x,dict(model['config'],frontend_spec=meta['detector_spec']),dsp(c))
def coordinates(model,a):
    z=model['scaler'].transform(a) if model['scaler'] is not None else a.copy()
    if model['config'].get('suppress_c0'):z[:,0]=0
    return z
def matching_costs(model,a):
    z=coordinates(model,a);mu=model['centers'];dist=((z[:,None,None,:]-mu[None,:,:,:])**2).sum(-1)
    return dict(frame_distances=dist,mean_euclidean=np.sqrt(((z.mean(0)-mu)**2).sum(-1)).min(1),hard_squared=dist.min(2).mean(0),query=z,centers=mu)
def infer(c,inp=None):
    inp=inp or prepare_input(c);results=[]
    for method in method_ids(c):
        t=time.perf_counter();m,meta=load_model(c,method,inp);a,diag=feature(inp['audio'],m,meta,c);scores=frontend.scores(m,a)
        p=prediction(dict(inp['row'],label_id=inp['truth']),scores,LABELS,inp['fold'],method)
        seg,measure,mask=frontend.detect(inp['audio'],dsp(c),'H1',meta['detector_spec']);region=region_selection(inp['audio'],seg,dsp(c),'middle')
        results.append(dict(method=method,model=m,meta=meta,features=a,scores=scores,prediction=p,diagnostics=diag,
            segment=seg,measure=measure,mask=mask,region=region,runtime_seconds=time.perf_counter()-t))
    return inp,results
def grid(task,c=None):
    values=[512,1024,2048] if task=='bt1' else [1,2,3,4,5]
    return [(v,f'baseline_fft_{v}' if task=='bt1' else f'baseline_mfcc_{v}',summary(f'baseline_fft_{v}' if task=='bt1' else f'baseline_mfcc_{v}',c)) for v in values]
def best_baseline(task,c=None):return sorted([x for x in grid(task,c) if task=='bt1' or x[0]>=2],key=lambda x:(-x[2]['accuracy'],x[0]))[0][1]
def comparison(c,baseline=None):
    baseline=baseline or best_baseline(c['task'],c);final=registry(c)['final'][c['task']];a,b=aligned(baseline,final,c)
    ok=lambda r:r['true_label_id']==r['pred_label_id'] and r['status']=='PASS'
    gained=sum(not ok(a[f]) and ok(b[f]) for f in a);lost=sum(ok(a[f]) and not ok(b[f]) for f in a)
    ma,mb=summary(baseline,c),summary(final,c);n=len(a);errors=n-round(ma['accuracy']*n)
    return dict(baseline=baseline,final=final,N=n,gained=gained,lost=lost,delta_pp=100*(mb['accuracy']-ma['accuracy']),
                error_reduction_pct=100*(gained-lost)/errors if errors else None,baseline_metrics=ma,final_metrics=mb)
def mfcc_trace(inp,result,c):
    seg=result['segment'];trace=frontend.mfcc_trace(inp['audio'][seg.start:seg.end],dsp(c));trace['indices']=result['region']['indices']
    np.testing.assert_allclose(trace['mfcc'][trace['indices']],result['features'],atol=1e-12,rtol=1e-12)
    return trace
