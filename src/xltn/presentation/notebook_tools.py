"""Reader-facing notebook helpers; same inference objects and numerical functions as run scripts."""
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display,Audio,Markdown
from .runtime import *
from . import plots
from .overview import method_label,method_level

pd.set_option('display.max_colwidth',70)
_original_examples=examples
def examples(before,after,c=None):
    """For BT2 prefer a separate, both-wrong example; scoring is unchanged."""
    chosen=_original_examples(before,after,c)
    if (c or {}).get('task')!='bt2':return chosen
    a,b=aligned(before,after,c);good=lambda r:r['status']=='PASS' and r['pred_label_id']==r['true_label_id']
    candidates=[f for f in sorted(a) if not good(a[f]) and not good(b[f]) and f!=chosen['lost']]
    if not candidates:candidates=[f for f in sorted(b) if not good(b[f]) and f!=chosen['lost']]
    chosen['failure']=next(iter(candidates),None)
    return chosen
def emit(fig,c,name):
    plots.export(fig,c,name)
    if c['show_figures']:plt.show()
    plt.close(fig)
def audio(x,c,sr=16000):
    if c.get('play_audio',True):display(Audio(x/max(1.,float(abs(x).max())),rate=sr,normalize=False))
def result_table(results):
    return pd.DataFrame([{'Phương pháp':method_label(r['method']),'Dữ liệu học':('Toàn bộ tập huấn luyện' if r['meta']['fold'] is None else 'Loại nhóm người nói đang xét'),'Nhãn thật':r['prediction']['true_label_id'] or 'Chưa biết','Dự đoán':r['prediction']['pred_label_id'],'Đúng/Sai':('Đúng' if r['prediction']['correct'] else 'Sai') if r['prediction']['true_label_id'] else 'Chưa có nhãn','Kích thước đặc trưng':r['features'].shape,'Thời gian (s)':r['runtime_seconds']} for r in results])
def costs(results):return pd.DataFrame({method_label(r['method']):-r['scores'] for r in results},index=LABELS)
def stats(ids,c):
    data=[]
    for n in ids:
        s=summary(n,c);data.append({'Phương pháp':method_label(n),'Số đúng':round(s['accuracy']*s['n_samples']),'Tổng số':s['n_samples'],'Accuracy (%)':100*s['accuracy'],'Macro-F1':s['macro_f1'],'Recall từng nguyên âm':s['per_class_recall']})
    return pd.DataFrame(data)
def parameters(c):
    return pd.DataFrame([{'NFFT' if c['task']=='bt1' else 'K':v,'Số chiều':v if c['task']=='bt1' else 13,'Số vector mẫu':5 if c['task']=='bt1' else 5*v,'Số đúng':round(s['accuracy']*s['n_samples']),'Tổng số':s['n_samples'],'Accuracy (%)':100*s['accuracy']} for v,n,s in grid(c['task'],c)])
def per_file(c,before=None):
    before=before or best_baseline(c['task'],c);after=registry(c)['final'][c['task']];a,b=aligned(before,after,c);records=[]
    for f in sorted(a):
        ok1=a[f]['pred_label_id']==a[f]['true_label_id'];ok2=b[f]['pred_label_id']==b[f]['true_label_id']
        records.append(dict(file_id=f,speaker=a[f]['speaker_id'],truth=a[f]['true_label_id'],baseline=a[f]['pred_label_id'],baseline_correct=ok1,improved=b[f]['pred_label_id'],improved_correct=ok2,change='gained' if not ok1 and ok2 else 'lost' if ok1 and not ok2 else 'both_correct' if ok2 else 'both_wrong'))
    return pd.DataFrame(records).rename(columns={'file_id':'File','speaker':'Người nói','truth':'Nhãn thật','baseline':'Theo đề','baseline_correct':'Theo đề đúng','improved':'Cải tiến','improved_correct':'Cải tiến đúng','change':'Thay đổi'}).replace({'both_correct':'Cùng đúng','both_wrong':'Cùng sai','gained':'Sửa đúng','lost':'Sai thêm'})
def main_evaluation(c):
    best=best_baseline(c['task'],c);p=comparison(c,best);display(stats([best,p['final']],c));display(pair_table(p))
    if c['task']=='bt2':
        same=comparison(c,'baseline_mfcc_2');display(Markdown('**So sánh cùng K2:**'));display(pair_table(same))
    if c['show_all_files']:
        with pd.option_context('display.max_rows',None):display(per_file(c))
    emit(plots.confusion(best,c),c,'baseline_best_confusion');emit(plots.confusion(p['final'],c),c,'improved_confusion')
    if p['delta_pp']<0:display(Markdown('**Nhận xét:** phương án cải tiến thấp hơn phương pháp theo đề tốt nhất trên tập đang xem. Tên gọi cải tiến không có nghĩa là luôn đạt accuracy cao hơn.'))

def pair_table(p):
    return pd.DataFrame([{'Tổng file':p['N'],'Sửa đúng':p['gained'],'Sai thêm':p['lost'],'Chênh lệch accuracy (điểm %)':p['delta_pp'],'Giảm lỗi tương đối (%)':p['error_reduction_pct']}])
def controls(c):
    base=ROOT/'experiments/bt1_bt2/final/controls';records=[]
    for p in base.glob('*/summary.json'):
        s=read_json(p)
        if s['config']['family']!=('fft' if c['task']=='bt1' else 'mfcc'):continue
        cfg=s['config'];parts=['FFT' if cfg['family']=='fft' else 'MFCC']
        if cfg.get('standardize'):parts.append('StandardScaler')
        if cfg.get('robust_scaler'):parts.append('RobustScaler')
        if cfg.get('suppress_c0'):parts.append('c0=0')
        parts.append('Soft' if cfg.get('tau') else 'Hard' if cfg.get('framewise') else 'Mean')
        parts.append('K='+str(cfg['k']) if 'k' in cfg else 'NFFT='+str(cfg.get('nfft',512)))
        if cfg.get('tau'):parts.append('tau='+str(cfg['tau']))
        if cfg.get('transform'):parts.append(str(cfg['transform']))
        records.append({'Phương pháp':' · '.join(parts),'Số đúng':round(s['accuracy']*s['n_samples']),'Tổng số':s['n_samples'],'Accuracy (%)':100*s['accuracy'],'Cách đánh giá':'Dữ liệu phát triển, Histogram σ3 cố định'})
    return pd.DataFrame(records)
def robustness(c):
    folder=ROOT/'experiments/bt1_bt2/final/robustness_oof'/registry(c)['final'][c['task']];rows=[]
    for snr in [20,10,0]:
        ss=[read_json(p) for p in folder.glob('*/benchmark.json') if read_json(p)['snr']==snr];values=[s['accuracy'] for s in ss]
        rows.append(dict(condition=f'AWGN {snr}dB',mean_pct=100*np.mean(values),sample_SD_pct=100*np.std(values,ddof=1),N_realizations=len(values),scope='development fold-local robustness'))
    for p in folder.glob('gain*/benchmark.json'):
        s=read_json(p);rows.append(dict(condition='Gain '+str(s['gain']),mean_pct=100*s['accuracy'],sample_SD_pct=None,N_realizations=1,scope='development fold-local robustness'))
    return pd.DataFrame(rows).drop(columns='scope').rename(columns={'condition':'Điều kiện','mean_pct':'Accuracy trung bình (%)','sample_SD_pct':'Độ lệch chuẩn mẫu (điểm %)','N_realizations':'Số lần tạo nhiễu'}).replace({'Gain 0.5':'Biên độ ×0,5','Gain 2.0':'Biên độ ×2'})
def case_table(c):
    base=best_baseline(c['task'],c);ids=examples(base,registry(c)['final'][c['task']],c)
    labels={'gained':'Sửa đúng','lost':'Sai thêm','failure':'Vẫn sai','success':'Nhận dạng đúng'}
    return pd.DataFrame([{'Loại trường hợp':labels[k],'File':f or 'Không có trường hợp này'} for k,f in ids.items()])
def show_case(fid,c,name):
    pool=dataset(c)+read_csv(ROOT/registry(c)['test_manifest']);row=next(r for r in pool if r['file_id']==fid)
    best=registry(c)['methods'][best_baseline(c['task'],c)]['config']
    cc=dict(c,audio_path=row['relative_path']);cc['baseline_fft_nfft' if c['task']=='bt1' else 'baseline_mfcc_k']=best.get('nfft',best.get('k'))
    inp,rs=infer(cc);display(result_table(rs));display(costs(rs));emit(plots.segmentation(inp,rs[-1],cc),cc,name+'_signal');emit(plots.scores(rs),cc,name+'_native_scores')
    if c['task']=='bt1':
        fig,axs=plt.subplots(1,len(rs),figsize=(12,4),layout='constrained')
        for ax,r in zip(np.atleast_1d(axs),rs):
            q=r['features'].mean(0);mu=r['model']['centers'][:,0];n=len(q);f=np.arange(n//2+1)*16000/n
            ax.plot(f,q[:n//2+1],label='query')
            for lab in list(dict.fromkeys([inp['truth'],r['prediction']['pred_label_id']])):
                if lab in LABELS:ax.plot(f,mu[LABELS.index(lab),:n//2+1],label='template /'+lab+'/')
            ax.legend();ax.set(xlabel='Hz',ylabel='Feature coordinate',title=r['method']+' · '+r['meta']['scope'])
        emit(fig,cc,name+'_true_pred_templates')
    return inp,rs
def cluster_view(r,c):
    from sklearn.decomposition import PCA
    rr,aa=plots.training_arrays(r,c);z=np.vstack([coordinates(r['model'],a) for a in aa]);pca=PCA(n_components=2).fit(z);xy=pca.transform(z);mu=pca.transform(r['model']['centers'].reshape(-1,13));colors=np.concatenate([np.full(len(a),LABELS.index(row['label_id'])) for row,a in zip(rr,aa)])
    k=r['model']['centers'].shape[1];fig,ax=plt.subplots(figsize=(10,5),layout='constrained');ax.scatter(xy[::4,0],xy[::4,1],c=colors[::4],cmap='tab10',s=5,alpha=.25);ax.scatter(mu[:,0],mu[:,1],c=np.repeat(np.arange(5),k),cmap='tab10',marker='X',s=120,edgecolor='black');ax.set(xlabel='PC1 (train-only illustration)',ylabel='PC2',title='Frames và centroids · classifier vẫn dùng MFCC13D');return fig
