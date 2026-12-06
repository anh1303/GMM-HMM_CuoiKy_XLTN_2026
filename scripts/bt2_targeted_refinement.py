"""Development-only post-evaluation BT2 audit and bounded refinement. Never evaluates test audio."""
from pathlib import Path
import argparse,pickle,time
import numpy as np
from xltn.artifacts import *
from xltn.data import read_manifest,load_audio,load_folds
from xltn.evaluation import prediction,export_evaluation,aggregate_folds
from xltn.vowels import frontend

SOURCE=Path('experiments/bt1_bt2/final');OUT=Path('experiments/bt2/targeted_refinement');LABELS=list('aeiou')

def verify_frozen():
    assert all(Path(p).exists() and sha256(p)==h for p,h in read_json(OUT/'frozen_before.json').items()),'Frozen BT1/official evidence changed'

class Development:
    def __init__(self):
        verify_frozen();self.rows=read_manifest('preflight/manifests/train_vowels.csv',Path.cwd());self.folds=load_folds('preflight/manifests/proposed_vowel_folds.csv',self.rows)
        self.audio={r['file_id']:load_audio(r['relative_path'])[0] for r in self.rows};self.dsp=read_json('configs/vowels/dsp.json');self.spec=read_json('configs/vowels/histogram_frontend.json');self.cache={}
        self.policies={int(f):v['selected']['spec'] for f,v in read_json(SOURCE/'boundary/fold_calibration.json').items()}
    def arrays(self,spec):
        key=digest(spec)
        if key not in self.cache:
            c=dict(family='mfcc',frontend='H1',region='middle',frontend_spec=spec)
            self.cache[key]=[frontend.features(self.audio[r['file_id']],c,self.dsp)[0] for r in self.rows]
        return self.cache[key]

def costs(model,a,matching):
    z=model['scaler'].transform(a) if model['scaler'] is not None else a.copy()
    if model['config'].get('suppress_c0'):z[:,0]=0
    mu=model['centers']
    if matching=='mean':return -np.linalg.norm(z.mean(0)-mu,axis=-1).min(1)
    d=((z[:,None,None,:]-mu[None,:,:,:])**2).sum(-1)
    if matching=='soft':
        from scipy.special import logsumexp
        tau=10.;return (tau*(logsumexp(-d/tau,axis=-1)-np.log(d.shape[-1]))).mean(0)
    return -d.min(2).mean(0)

def recommendation_scores(bundle,a):
    """Explicit research-only adapter; never route a mean recommendation through production hard scoring."""
    assert bundle['schema']=='bt2_recommendation_v1'
    assert bundle['matching']=='mean' and bundle['model']['config']['suppress_c0']
    return costs(bundle['model'],a,bundle['matching'])

def audit():
    e=Development();reg=read_json('configs/vowels/delivery_registry.json');m=pickle.loads(Path(reg['methods']['mfcc_suppress_c0']['all_train']['path']).read_bytes())
    raw=e.arrays(e.spec);stack=np.vstack(raw);scale=np.std(stack,axis=0);scale[scale==0]=1
    mean_error=float(np.max(abs(stack.mean(0)-m['scaler'].mean_)));scale_error=float(np.max(abs(scale-m['scaler'].scale_)))
    assert mean_error<1e-10 and scale_error<1e-10
    assert set(m['train_ids'])=={r['file_id'] for r in e.rows} and set(m['scaler_fit_ids'])==set(m['train_ids'])
    assert m['labels']==LABELS and m['centers'].shape==(5,2,13) and np.all(m['centers'][:,:,0]==0)
    np.testing.assert_allclose(costs(m,raw[0],'hard'),frontend.scores(m,raw[0]),atol=1e-12)
    expected_frames=sum(len(a) for a in raw);assert sum(z['frames'] for z in m['diagnostics'])==expected_frames
    # Descriptive aggregation only: saved test scores/predictions, never test audio or error-driven design.
    official={}
    for name in ['baseline_mfcc_1','baseline_mfcc_2','baseline_mfcc_3','baseline_mfcc_4','baseline_mfcc_5','mfcc_suppress_c0']:
        rows=read_csv(SOURCE/'official'/name/'predictions.csv');native=read_csv(SOURCE/'official'/name/'native_scores.csv');lookup={r['file_id']:r for r in rows}
        for z in native:assert LABELS[np.argmax([float(z[l]) for l in LABELS])]==lookup[z['file_id']]['pred_label_id']
        metrics=aggregate_folds(rows,LABELS);saved=read_json(SOURCE/'official'/name/'metrics.json');assert metrics['accuracy']==saved['accuracy']
        official[name]=metrics
    paired=[]
    final={r['file_id']:r for r in read_csv(SOURCE/'official/mfcc_suppress_c0/predictions.csv')}
    for base in ['baseline_mfcc_2','baseline_mfcc_4']:
        before={r['file_id']:r for r in read_csv(SOURCE/'official'/base/'predictions.csv')};assert set(before)==set(final)
        gain=lost=0
        for fid,r in before.items():
            assert r['true_label_id']==final[fid]['true_label_id'];a=r['true_label_id']==r['pred_label_id'];b=final[fid]['true_label_id']==final[fid]['pred_label_id'];gain+=not a and b;lost+=a and not b
        paired.append(dict(baseline=base,gained=gain,lost=lost))
    write_json(OUT/'stageA_audit.json',dict(status='PASS',official_descriptive_metrics=official,official_aggregate_pairs=paired,
        scaler_mean_max_error=mean_error,scaler_scale_max_error=scale_error,Kmeans_train_frames=expected_frames,
        scaler_centroid_calibration_train_only=True,c0_order='raw MFCC13 -> train scaler -> c0=0 -> KMeans; identical at inference',
        native_hard_formula='negative mean_t(min_k squared Euclidean)',label_order=LABELS,
        official_audio_read_in_refinement=False,official_per_file_errors_not_used_for_design=True,
        source_reports_read=['HISTOGRAM_BASELINE_REPORT.md','HISTOGRAM_BT2_REASSESSMENT.md','HISTOGRAM_FAIR_COMPARISON.md','HISTOGRAM_FINAL_METHOD_RECOMMENDATION.md','HISTOGRAM_BOUNDARY_CALIBRATION.md','FINALIZATION_REPORT.md']))
    for name in ['HISTOGRAM_BASELINE_REPORT.md','HISTOGRAM_BT2_REASSESSMENT.md','HISTOGRAM_FAIR_COMPARISON.md','HISTOGRAM_FINAL_METHOD_RECOMMENDATION.md','HISTOGRAM_BOUNDARY_CALIBRATION.md','FINALIZATION_REPORT.md']:assert (Path('reports/bt1_bt2')/name).read_text()
    summaries=[]
    sources=[('fixed_sigma3',SOURCE/'controls'),('fold_local',SOURCE/'oof'),('initial_histogram_scope',SOURCE/'development_prior/initial_h1')]
    for scope,root in sources:
        for folder in root.iterdir():
            if not (folder/'predictions.csv').exists():continue
            path=folder/'summary.json';s=read_json(path) if path.exists() else {};c=s.get('config')
            if c is None:
                slot=reg['methods'].get(folder.name);c=slot['config'] if slot else None
            if not c or c['family']!='mfcc':continue
            rows=read_csv(folder/'predictions.csv');metrics=aggregate_folds(rows,LABELS)
            summaries.append(dict(scope=scope,id=folder.name,folder=str(folder),config=c,**metrics,
                model_bytes=sum(p.stat().st_size for p in folder.glob('*.pkl')),fold_correct={f:round(m['accuracy']*m['n_samples']) for f,m in metrics['fold_metrics'].items()}))
    write_json(OUT/'stageB_existing_evidence.json',summaries)
    write_csv(OUT/'existing_evidence.csv',[dict(scope=s['scope'],id=s['id'],k=s['config'].get('k',1),scaler='Robust' if s['config'].get('robust_scaler') else 'Standard' if s['config'].get('standardize') else 'none',suppress_c0=s['config'].get('suppress_c0',False),matching='soft' if s['config'].get('tau') else 'hard' if s['config'].get('framewise') else 'mean',correct=round(s['accuracy']*s['n_samples']),macro_f1=s['macro_f1'],fold_mean=s['fold_accuracy_mean'],fold_sd=s['fold_accuracy_sample_sd'],fold_correct=str(s['fold_correct']),model_bytes=s['model_bytes']) for s in summaries])
    print('Audit PASS; reused',len(summaries),'Histogram development configurations; official aggregates only')

def clean():
    assert read_json(OUT/'stageA_audit.json')['status']=='PASS'
    # Candidate list selected from DEVELOPMENT families, not from which baseline won on test.
    protocol=dict(families=dict(A='raw mean K2–5 reuse',B='StandardScaler mean K2–5',C='same B scaler/centroids hard K2–5',D='c0 suppressed mean/hard K2 and K4'),
        learned_configurations_max=5,config_budget=12,scoring_only_no_refit=True,optional_controls='not opened before bounded core results',
        shortlist_rule='compare consistency across five folds,paired errors,variance,robustness and complexity; nested bounded families if selection stability is unclear',
        stopping_rule='complete core matrix,at most two robustness alternatives and one recommendation; no test evaluation or coefficient grid',
        official_test_seen_before_research=True,official_scores_not_selection_inputs=True)
    if (OUT/'protocol.json').exists():assert read_json(OUT/'protocol.json')==protocol
    else:write_json(OUT/'protocol.json',protocol)
    e=Development();results=[];fit_events=[]
    groups=[('raw',k) for k in [2,3,4,5]]+[('scaled',k) for k in [2,3,4,5]]+[('c0',k) for k in [2,4]]
    for policy,k in groups:
        c=dict(family='mfcc',frontend='H1',region='middle',k=k)
        if policy!='raw':c['standardize']=True
        if policy=='c0':c.update(suppress_c0=True,framewise=True)
        models={};source_paths={};t=time.perf_counter()
        model_folder=OUT/'models'/f'{policy}_K{k}';model_folder.mkdir(parents=True,exist_ok=True)
        for f in range(5):
            path=model_folder/f'fold{f}.pkl';spec=e.policies[f];train=[i for i,r in enumerate(e.rows) if e.folds[r['file_id']]!=f];arrays=e.arrays(spec)
            if path.exists():model=pickle.loads(path.read_bytes());origin='resume'
            elif policy=='raw':
                origin=str(SOURCE/'oof'/f'baseline_mfcc_{k}'/f'fold{f}.pkl');model=pickle.loads(Path(origin).read_bytes())
            elif policy=='c0' and k==2:
                origin=str(SOURCE/'oof/mfcc_suppress_c0'/f'fold{f}.pkl');model=pickle.loads(Path(origin).read_bytes())
            elif policy=='scaled' and spec==e.spec:
                origin=str(SOURCE/'controls'/f'mfcc_scaled_mean_K{k}'/f'fold{f}.pkl');model=pickle.loads(Path(origin).read_bytes())
            else:
                model=frontend.fit([e.rows[i] for i in train],[arrays[i] for i in train],c);origin='NEW_TRAIN_ONLY_FIT';fit_events.append(dict(policy=policy,k=k,fold=f))
            assert set(model['train_ids'])=={e.rows[i]['file_id'] for i in train}
            model['refinement_spec']=spec;models[f]=model;source_paths[f]=origin
            if not path.exists():path.write_bytes(pickle.dumps(model))
        matchings=['mean'] if policy=='raw' else ['mean','hard']
        for matching in matchings:
            name=f'{policy}_{matching}_K{k}';folder=OUT/'clean'/name
            if (folder/'summary.json').exists():results.append(read_json(folder/'summary.json'));continue
            records=[];native=[]
            for f in range(5):
                arrays=e.arrays(e.policies[f]);model=models[f]
                for i,row in enumerate(e.rows):
                    if e.folds[row['file_id']]!=f:continue
                    score=costs(model,arrays[i],matching);records.append(prediction(row,score,LABELS,f,name));native.append(dict(file_id=row['file_id'],fold=f,**dict(zip(LABELS,map(float,score)))))
            m=export_evaluation(folder,records,LABELS);write_csv(folder/'native_scores.csv',native)
            s=dict(id=name,policy=policy,k=k,matching=matching,config=c,**m,model_folder=str(model_folder),model_bytes=sum(p.stat().st_size for p in model_folder.glob('*.pkl')),origins=source_paths,seconds=time.perf_counter()-t)
            write_json(folder/'summary.json',s);results.append(s);print(name,round(m['accuracy']*m['n_samples']),flush=True)
    write_json(OUT/'clean_summary.json',results);write_json(OUT/'fit_events.json',fit_events)
    verify_frozen()

def calibrate(e,train_ids):
    labels=[r for r in read_csv(SOURCE/'boundary/visual_reference/labels_provisional.csv') if r['role']=='fit' and r['file_id'] in train_ids]
    if not labels:return e.spec
    def measure(spec):
        losses=[];miss=[];fallback=0
        for r in labels:
            s,_,_=frontend.detect(e.audio[r['file_id']],e.dsp,'H1',spec);a,b=s.start/16000,s.end/16000
            losses.append(500*(max(float(r['onset_low_s'])-a,0,a-float(r['onset_high_s']))+max(float(r['offset_low_s'])-b,0,b-float(r['offset_high_s']))))
            miss.append(1000*(max(a-float(r['onset_high_s']),0)+max(float(r['offset_low_s'])-b,0)));fallback+=bool(s.fallback)
        return dict(spec=spec,loss=float(np.mean(losses)),worst=max(miss),affected=sum(x>1e-8 for x in miss),fallback=fallback)
    candidates=[measure(dict(e.spec,smoothing_sigma=s)) for s in [1.,2.,3.]];base=candidates[0]
    def best(values):
        valid=[z for z in values if z['fallback']<=2 and z['worst']<=base['worst']+10+1e-8 and z['affected']<=base['affected']+1]
        return min(valid,key=lambda z:(round(z['loss'],6),z['spec']['smoothing_sigma'],abs(z['spec']['padding_ms']-20)))
    smoothing=best(candidates);candidates.extend(measure(dict(smoothing['spec'],padding_ms=p)) for p in [0,10])
    return best(candidates)['spec']

def nested():
    from sklearn.model_selection import GroupKFold
    protocol=dict(outer='existing locked5 speaker folds',inner='3 GroupKFold,shuffle=True,random_state42',
        families={'scaled_mean':[2,3,4,5],'scaled_hard':[2,3,4,5],'c0_mean':[2,4],'c0_hard':[2,4]},
        selection='within1 inner correct file of maximum choose smallerK; all outer scores reported,never expand candidates',
        same_centroids_reuse=True,inner_frontend_calibration='same locked policy using inner train boundary labels only',
        maximum_inner_fits=90,outer_models='reuse existing exact train-fold models and scores',new_candidate_geometries=0,
        purpose='bounded model-selection stability check,not a new search or unbiased independent test')
    if (OUT/'nested/protocol.json').exists():assert read_json(OUT/'nested/protocol.json')==protocol
    else:write_json(OUT/'nested/protocol.json',protocol)
    e=Development();records={f:[] for f in protocol['families']};selections=[];fit_count=0
    for outer in range(5):
        path=OUT/'nested'/f'outer{outer}.json'
        if path.exists():
            saved=read_json(path);selections.extend(saved['selections'])
            for fam,rr in saved['records'].items():records[fam].extend(rr)
            continue
        ids=[i for i,r in enumerate(e.rows) if e.folds[r['file_id']]!=outer];speakers=np.array([e.rows[i]['speaker_id'] for i in ids]);inner_preds={f'{p}_{m}_K{k}':[] for p,ks in [('scaled',[2,3,4,5]),('c0',[2,4])] for m in ['mean','hard'] for k in ks}
        for inner,(tr,va) in enumerate(GroupKFold(n_splits=3,shuffle=True,random_state=42).split(ids,groups=speakers)):
            train=[ids[i] for i in tr];val=[ids[i] for i in va];spec=calibrate(e,{e.rows[i]['file_id'] for i in train});arrays=e.arrays(spec)
            assert not {e.rows[i]['speaker_id'] for i in train}&{e.rows[i]['speaker_id'] for i in val}
            for policy,ks in [('scaled',[2,3,4,5]),('c0',[2,4])]:
                for k in ks:
                    c=dict(family='mfcc',frontend='H1',region='middle',k=k,standardize=True)
                    if policy=='c0':c.update(suppress_c0=True,framewise=True)
                    model=frontend.fit([e.rows[i] for i in train],[arrays[i] for i in train],c);fit_count+=1
                    for matching in ['mean','hard']:
                        name=f'{policy}_{matching}_K{k}'
                        for i in val:inner_preds[name].append(prediction(e.rows[i],costs(model,arrays[i],matching),LABELS,inner,name))
        inner_metrics={name:aggregate_folds(rr,LABELS) for name,rr in inner_preds.items()};outer_selection=[];outer_records={}
        for family,ks in protocol['families'].items():
            names=[family+f'_K{k}' for k in ks];maximum=max(round(inner_metrics[n]['accuracy']*inner_metrics[n]['n_samples']) for n in names)
            eligible=[n for n in names if round(inner_metrics[n]['accuracy']*inner_metrics[n]['n_samples'])>=maximum-1];chosen=min(eligible,key=lambda n:int(n.rsplit('K',1)[1]))
            rr=[r for r in read_csv(OUT/'clean'/chosen/'predictions.csv') if int(r['fold_id'])==outer]
            outer_records[family]=rr;records[family].extend(rr)
            choice=dict(outer_fold=outer,family=family,chosen=chosen,inner_accuracy=inner_metrics[chosen]['accuracy'],train_files=len(ids),outer_validation_files=len(rr));outer_selection.append(choice);selections.append(choice)
        write_json(path,dict(selections=outer_selection,records=outer_records,inner_metrics=inner_metrics))
        print('nested outer',outer,'complete',flush=True)
    summary={}
    for family,rr in records.items():summary[family]=export_evaluation(OUT/'nested'/family,rr,LABELS)
    write_json(OUT/'nested/summary.json',dict(families=summary,selections=selections,new_inner_fits=fit_count,outer_fits=0,official_audio_read=False))
    verify_frozen()

def robustness():
    targets=['c0_mean_K2','scaled_hard_K4']
    protocol=dict(targets=targets,conditions='gain0.5/2; AWGN20/10/0dB,original+101/202/303/404',new_fits=0,
        selected_before_robustness='two tied129/140 development alternatives; simple meanK2 vs retained-c0 hardK4; incumbent robustness reused',
        stopping_rule='only two named alternatives,do not evaluate official test or expand temperature/weights')
    if (OUT/'robustness_protocol.json').exists():assert read_json(OUT/'robustness_protocol.json')==protocol
    else:write_json(OUT/'robustness_protocol.json',protocol)
    e=Development();from xltn.segmentation import segment
    meta={(int(z['seed']),int(z['snr_db']),z['file_id']):z for z in read_json(SOURCE/'noise/repeated_metadata.json')}
    models={n:{f:pickle.loads((Path(read_json(OUT/'clean'/n/'summary.json')['model_folder'])/f'fold{f}.pkl').read_bytes()) for f in range(5)} for n in targets};summaries=[]
    for seed,snr,gain in [(0,None,.5),(0,None,2.)]+[(s,n,1.) for s in ['original',101,202,303,404] for n in [20,10,0]]:
        condition=f'gain{gain}' if snr is None else f'{seed}_snr{snr}'
        for name in targets:
            folder=OUT/'robustness'/name/condition
            if (folder/'benchmark.json').exists():summaries.append(read_json(folder/'benchmark.json'));continue
            matching=read_json(OUT/'clean'/name/'summary.json')['matching'];rr=[]
            for row in e.rows:
                fid=row['file_id'];f=e.folds[fid];x=e.audio[fid]
                if snr is None:y=x*gain
                elif seed=='original':
                    with np.load(SOURCE/'noise/original'/f'snr{snr}'/(fid+'.npz')) as z:y=z['audio']
                else:
                    import hashlib
                    # Preserve the locked historical power reference,not a new segmentation method.
                    d=read_json('configs/dsp_baseline.json');s,_,_=segment(x,d);integer=int.from_bytes(hashlib.sha256(f'{seed}:{fid}:snr{snr}'.encode()).digest()[:8],'little');noise=np.random.default_rng(integer).normal(size=len(x));noise*=np.sqrt(np.mean(x[s.start:s.end]**2)/(np.mean(noise[s.start:s.end]**2)*10**(snr/10)));y=x+noise
                    assert hashlib.sha256(y.tobytes()).hexdigest()==meta[(seed,snr,fid)]['array_sha256']
                a,_=frontend.features(y,dict(family='mfcc',frontend='H1',region='middle',frontend_spec=e.policies[f]),e.dsp)
                rr.append(prediction(row,costs(models[name][f],a,matching),LABELS,f,name))
            m=export_evaluation(folder,rr,LABELS);z=dict(id=name,seed=seed,snr=snr,gain=gain,condition=condition,**m);write_json(folder/'benchmark.json',z);summaries.append(z)
        print('robustness',condition,'complete',flush=True)
    write_json(OUT/'robustness_summary.json',summaries);verify_frozen()

def freeze_recommendation():
    from datetime import datetime,timezone
    verify_frozen();folder=OUT/'recommendation';folder.mkdir(exist_ok=True)
    if (folder/'spec.json').exists():
        assert sha256(folder/'all_train.pkl')==read_json(folder/'checkpoint.json')['sha256'];return
    assert (OUT/'nested/summary.json').exists() and (OUT/'robustness_summary.json').exists()
    reg=read_json('configs/vowels/delivery_registry.json');slot=reg['methods']['mfcc_suppress_c0']['all_train']
    assert sha256(slot['path'])==slot['sha256'];model=pickle.loads(Path(slot['path']).read_bytes())
    rows=read_csv(reg['manifest']);assert set(model['train_ids'])==set(model['scaler_fit_ids'])=={r['file_id'] for r in rows}
    spec=dict(id='c0_mean_K2',locked_at_utc=datetime.now(timezone.utc).isoformat(),
        config=dict(family='mfcc',frontend='H1',region='middle',k=2,standardize=True,suppress_c0=True,framewise=False),
        matching='negative min_k Euclidean(mean_t(z_t),centroid_class_k)',
        transform='train StandardScaler then c0=0 for both clustering and inference',
        frontend_spec=slot['detector_spec'],dsp=read_json(reg['dsp']),label_order=LABELS,
        train_manifest_sha256=sha256(reg['manifest']),folds_sha256=reg['folds_sha256'],
        learned_parameters_reused_from=slot['path'],source_checkpoint_sha256=slot['sha256'],
        rationale='tied best clean129/140; simpler meanK2; lower fold SD; gain and AWGN stronger than retained-c0 hardK4; nested c0_mean128/140,not an independent test',
        research_scoring_source_sha256=sha256(__file__),
        numerical_source_sha256=sha256('src/xltn/vowels/frontend.py'),
        official_test_previously_seen=True,production_migration=False)
    write_json(folder/'spec.json',spec)
    bundle=dict(schema='bt2_recommendation_v1',model=model,matching='mean',spec_sha256=sha256(folder/'spec.json'))
    (folder/'all_train.pkl').write_bytes(pickle.dumps(bundle))
    write_json(folder/'checkpoint.json',dict(path=str(folder/'all_train.pkl'),sha256=sha256(folder/'all_train.pkl'),
        spec_sha256=sha256(folder/'spec.json'),train_files=140,new_all_train_fits=0,
        compatible_scaler_and_centroids_reused=True,adapter='scripts/bt2_targeted_refinement.py:recommendation_scores',
        warning='wrapper matching is authoritative; inner model retains original hard config for provenance; do not call production scores directly'))
    print('Frozen c0_mean_K2; reused exact all-train scaler/centroids; zero new all-train fits')

def authorized_test(authorized):
    if not authorized:raise ValueError('Explicit authorization required before test audio I/O')
    verify_frozen();folder=OUT/'recommendation';spec=read_json(folder/'spec.json');check=read_json(folder/'checkpoint.json')
    assert check['spec_sha256']==sha256(folder/'spec.json') and check['sha256']==sha256(folder/'all_train.pkl')
    assert spec['research_scoring_source_sha256']==sha256(__file__)
    assert spec['numerical_source_sha256']==sha256('src/xltn/vowels/frontend.py')
    bundle=pickle.loads((folder/'all_train.pkl').read_bytes());assert bundle['spec_sha256']==check['spec_sha256']
    rows=read_csv(SOURCE/'test_manifest.csv');train=read_csv('preflight/manifests/train_vowels.csv')
    assert not {r['speaker_id'] for r in rows}&{r['speaker_id'] for r in train}
    assert not {r['sha256'] for r in rows}&{r['sha256'] for r in train}
    dest=OUT/'revised_official/c0_mean_K2'
    guard=dict(spec_sha256=check['spec_sha256'],checkpoint_sha256=check['sha256'],test_manifest_sha256=sha256(SOURCE/'test_manifest.csv'),
        authorization='User: tiến hành thử trên test',scope='revised post-evaluation; not independent blind test',new_fits=0)
    if (dest/'metrics.json').exists():
        assert read_json(dest/'evaluation_guard.json')==guard;print('Reused compatible revised official results');return
    records=[];native=[];diags=[];t=time.perf_counter()
    for r in rows:
        assert sha256(r['relative_path'])==r['sha256'];x,_,_=load_audio(r['relative_path'])
        a,d=frontend.features(x,dict(spec['config'],frontend_spec=spec['frontend_spec']),spec['dsp'])
        scores=recommendation_scores(bundle,a);records.append(prediction(r,scores,LABELS,'post_evaluation',spec['id']))
        native.append(dict(file_id=r['file_id'],**dict(zip(LABELS,map(float,scores)))));diags.append(dict(file_id=r['file_id'],**d))
    metrics=export_evaluation(dest,records,LABELS);write_csv(dest/'native_scores.csv',native);write_csv(dest/'diagnostics.csv',diags)
    write_json(dest/'evaluation_guard.json',guard);write_json(dest/'timing.json',dict(seconds=time.perf_counter()-t,new_fits=0))
    verify_frozen();print('Revised post-evaluation:',round(metrics['accuracy']*len(rows)),'/',len(rows),'macro-F1',metrics['macro_f1'])

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['audit','clean','nested','robustness','freeze','authorized-test']);p.add_argument('--authorized-official',action='store_true');a=p.parse_args()
    if a.stage=='authorized-test':authorized_test(a.authorized_official)
    else:{'audit':audit,'clean':clean,'nested':nested,'robustness':robustness,'freeze':freeze_recommendation}[a.stage]()

if __name__=='__main__':main()
