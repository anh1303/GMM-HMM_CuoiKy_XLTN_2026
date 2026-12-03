"""Plots from the very same query/model objects used by terminal and notebooks."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from .runtime import *
from xltn.dsp import frames
from .overview import method_label

def scope_label(meta):
    return 'Toàn bộ tập huấn luyện' if meta['fold'] is None else 'Huấn luyện không có nhóm người nói đang xét'

def segmentation(inp,r,c):
    s,m=r['segment'],r['measure'];fig,axs=plt.subplots(3,1,figsize=(12,9),layout='constrained')
    axs[0].plot(np.arange(len(inp['audio']))/inp['sr'],inp['audio'],lw=.6,color='#334155');axs[0].axvspan(s.start/inp['sr'],s.end/inp['sr'],alpha=.2,color='#0f766e',label='Speech sau padding/merge')
    reg=r['region'];axs[0].axvspan(reg['nominal_middle_start']/inp['sr'],reg['nominal_middle_end']/inp['sr'],alpha=.3,color='#f59e0b',label='1/3 giữa');axs[0].legend();axs[0].set(ylabel='Biên độ',title=f"Phân đoạn Histogram · {reg['n_frames']} khung ổn định")
    axs[1].plot(m['times'],m['energy_db'],label='10 log10 STE');axs[1].axhline(s.high_db,color='crimson',label=f'T={s.high_db:.2f} dB');axs[1].set(ylabel='Log-STE (dB)');axs[1].legend(loc='upper right')
    ax=axs[1].twinx();ax.step(m['times'],r['mask'],color='#0f766e',alpha=.3);ax.set(ylabel='Speech mask',ylim=(-.1,2))
    hh=m['energy_histogram'];axs[2].bar(hh['centers'],hh['counts'],width=np.diff(hh['centers']).mean(),alpha=.25,label='Histogram gốc');axs[2].plot(hh['centers'],hh['smooth'],label='Gaussian smoothing')
    for j,p in enumerate(hh['peaks'][:2]):
        axs[2].scatter(hh['centers'][p],hh['smooth'][p],s=60);axs[2].annotate(f'M{j+1}={hh["centers"][p]:.2f}',(hh['centers'][p],hh['smooth'][p]),xytext=(8,8),textcoords='offset points')
    axs[2].axvline(s.high_db,color='crimson',label='Ngưỡng phân đoạn');axs[2].set(xlabel='Log-STE (dB)',ylabel='Số khung',title=('Dùng ngưỡng Otsu: không đủ hai đỉnh tin cậy' if s.fallback and 'otsu' in s.fallback else s.fallback) or 'Hai đỉnh đầu theo vị trí, không theo độ cao');axs[2].legend()
    return fig

def spectrogram(inp,r,c):
    fig,axs=plt.subplots(2,1,figsize=(12,6),layout='constrained');sr=inp['sr'];x=inp['audio']
    axs[0].plot(np.arange(len(x))/sr,x,lw=.5);axs[0].set(ylabel='Biên độ',title='Waveform và spectrogram của cùng query')
    _,_,_,im=axs[1].specgram(x,NFFT=480,Fs=sr,noverlap=320,cmap='magma');fig.colorbar(im,ax=axs[1],label='Power (dB/Hz)');axs[1].set(xlabel='Thời gian (s)',ylabel='Tần số (Hz)',ylim=(0,sr/2))
    for ax in axs:
        ax.axvline(r['segment'].start/sr,c='limegreen');ax.axvline(r['segment'].end/sr,c='limegreen')
    return fig

def frame_arrays(inp,r,c,preemphasis=False):
    crop=inp['audio'][r['segment'].start:r['segment'].end];dc=crop-crop.mean()
    if preemphasis:dc=np.r_[dc[0],dc[1:]-dsp(c)['mfcc']['preemphasis']*dc[:-1]]
    fr,starts=frames(dc,inp['sr'],30,10,pad_short=True);idx=int(r['region']['indices'][len(r['region']['indices'])//2]);return fr,idx,np.hamming(fr.shape[1])

def framing(inp,r,c):
    fr,i,w=frame_arrays(inp,r,c);t=np.arange(len(w))/16;fig,axs=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for ax,y,title in zip(axs,[fr[i],w,fr[i]*w],['Frame stable thật','Hamming đối xứng','Frame sau windowing']):ax.plot(t,y);ax.set(xlabel='Thời gian trong frame (ms)',title=title)
    axs[0].set_ylabel('Biên độ');axs[1].set_ylabel('Trọng số');axs[2].set_ylabel('Biên độ');return fig

def fft_sampling(inp,r,c):
    fr,i,w=frame_arrays(inp,r,c);fig,axs=plt.subplots(1,2,figsize=(13,4),layout='constrained')
    for n in [512,1024,2048]:axs[0].plot(np.arange(n//2+1)*inp['sr']/n,abs(np.fft.fft(fr[i]*w,n))[:n//2+1],label=f'NFFT={n}')
    a=abs(np.fft.fft(fr*w,n=512,axis=1))[r['region']['indices']]
    for y in a[:5]:axs[1].plot(np.arange(257)*inp['sr']/512,y[:257],alpha=.3)
    axs[1].plot(np.arange(257)*inp['sr']/512,a.mean(0)[:257],c='black',label='Utterance mean')
    for ax in axs:ax.set(xlabel='Tần số (Hz)',ylabel='Magnitude');ax.legend()
    axs[0].set_title('Cùng frame 30 ms, chỉ đổi zero-padding');axs[1].set_title('Stable frames → mean spectrum');return fig

def templates(model,meta,family):
    fig,ax=plt.subplots(figsize=(11,4),layout='constrained')
    for label,mu in zip(LABELS,model['centers'][:,0]):
        n=len(mu);ax.plot(np.arange(n//2+1)*16000/n,mu[:n//2+1],label='/'+label+'/') if family=='fft' else ax.plot(np.arange(13),mu,'o-',label='/'+label+'/')
    ax.set(xlabel='Tần số (Hz)' if family=='fft' else 'Hệ số c0–c12',ylabel='Độ lớn FFT' if family=='fft' else 'MFCC',title='Năm vector nguyên âm · '+method_label(meta['method'])+'\n'+scope_label(meta));ax.legend(ncol=5);return fig

def parameter_grid(task,c):
    data=grid(task,c);fig,ax=plt.subplots(figsize=(10,4),layout='constrained');pos=np.arange(len(data));values=[100*s['accuracy'] for _,_,s in data]
    ax.bar(pos,values,color='#0f766e');ax.set(xticks=pos,xticklabels=[v for v,_,_ in data],ylim=(0,105),xlabel='NFFT' if task=='bt1' else 'K · MFCC13',ylabel='OOF accuracy (%)',title='Bảng khảo sát theo đề · fold-local grouped OOF')
    ax.set(ylabel='Độ chính xác (%)',title='Khảo sát theo đề · '+('tập kiểm thử' if c.get('result_set')=='official' else 'kiểm định chéo theo người nói'))
    for i,(_,_,s) in enumerate(data):ax.text(i,values[i]+1,f"{round(s['accuracy']*s['n_samples'])}/{s['n_samples']}\n{values[i]:.2f}%",ha='center')
    return fig

def confusion(method,c):
    s=summary(method,c);a=np.array(s['confusion_counts']);fig,ax=plt.subplots(figsize=(7,5.5),layout='constrained');im=ax.imshow(a,cmap='Blues');fig.colorbar(im,ax=ax,label='Số bản ghi')
    diagonal=np.diag(a[:,:5]);maximum=diagonal.max();off=a[:,:5].copy();np.fill_diagonal(off,0)
    for i in range(5):
        for j in range(6):
            ax.text(j,i,str(a[i,j]),ha='center',va='center',color='white' if a[i,j]>a.max()/2 else 'black')
            if i==j and a[i,j]==maximum:ax.add_patch(Rectangle((j-.48,i-.48),.96,.96,fill=False,ec='limegreen',lw=2))
            elif j<5 and i!=j and off.max()>0 and a[i,j]==off.max():ax.add_patch(Rectangle((j-.48,i-.48),.96,.96,fill=False,ec='crimson',lw=2))
    ax.set(xticks=range(6),xticklabels=LABELS+['Lỗi'],yticks=range(5),yticklabels=LABELS,xlabel='Nhãn dự đoán',ylabel='Nhãn thật',title=f"{method_label(method)}\n{round(s['accuracy']*s['n_samples'])}/{s['n_samples']} · xanh: đúng nhiều nhất; đỏ: sai nhiều nhất")
    return fig

def scores(results):
    fig,axs=plt.subplots(1,len(results),figsize=(6*len(results),4),squeeze=False,layout='constrained')
    for ax,r in zip(axs.flat,results):
        ax.bar(LABELS,-r['scores'],color=['#0f766e' if l==r['prediction']['pred_label_id'] else '#94a3b8' for l in LABELS]);ax.set(xlabel='Nguyên âm',ylabel='Khoảng cách bình phương' if r['model']['config'].get('framewise') else 'Khoảng cách Euclidean',title=method_label(r['method'])+f" → /{r['prediction']['pred_label_id']}/")
    return fig

def fft_gain(inp,r,c):
    fr,i,w=frame_arrays(inp,r,c);a=abs(np.fft.fft(fr*w,n=512,axis=1))[r['region']['indices']];fig,axs=plt.subplots(1,3,figsize=(15,4),layout='constrained');f=np.arange(257)*16000/512
    for g in [.5,1.,2.]:
        raw=a*g;mean=raw.mean(0);frame_mean=(raw/np.maximum(np.linalg.norm(raw,axis=1,keepdims=True),1e-12)).mean(0);unit=mean/max(np.linalg.norm(mean),1e-12)
        for ax,y in zip(axs,[mean,frame_mean,unit]):ax.plot(f,y[:257],label=f'gain={g}')
    for ax,title in zip(axs,['Phổ thô trung bình','Chuẩn hóa từng khung → trung bình','Trung bình → chuẩn hóa lần phát âm']):ax.set(xlabel='Hz',ylabel='Giá trị đặc trưng',title=title);ax.legend()
    return fig

def mfcc_steps(inp,r,c):
    t=mfcc_trace(inp,r,c);i=int(t['indices'][len(t['indices'])//2]);crop=inp['audio'][r['segment'].start:r['segment'].end];dc=crop-crop.mean();pre=np.r_[dc[0],dc[1:]-.97*dc[:-1]]
    fig,axs=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    axs[0,0].plot(np.arange(len(crop))/16000,crop,label='gốc');axs[0,0].plot(np.arange(len(dc))/16000,dc,alpha=.6,label='DC removed');axs[0,0].plot(np.arange(len(pre))/16000,pre,alpha=.5,label='preemphasis');axs[0,0].legend(fontsize=8);axs[0,0].set(xlabel='Time in crop (s)',ylabel='Amplitude',title='DC và pre-emphasis')
    axs[0,1].plot(np.arange(480)/16,t['windowed'][i]);axs[0,1].set(xlabel='Time in stable frame (ms)',ylabel='Amplitude',title='Frame thật sau Hamming')
    axs[0,2].plot(np.arange(257)*16000/512,t['magnitude'][i]**2);axs[0,2].set(xlabel='Hz',ylabel='Power',title='Power spectrum')
    for bank in t['bank']:axs[1,0].plot(np.arange(257)*16000/512,bank,lw=.7)
    axs[1,0].set(xlabel='Hz',ylabel='Filter weight',title='26 Mel filters, HTK')
    axs[1,1].plot(t['mel'][:,i]);axs[1,1].set(xlabel='Mel bin',ylabel='Energy',title='Mel integration')
    axs[1,2].plot(t['logmel'][:,i]);axs[1,2].set(xlabel='Mel bin',ylabel='Natural log energy',title='Log-Mel (floor 1e-12)')
    fig2,axs2=plt.subplots(1,2,figsize=(12,4),layout='constrained');axs2[0].plot(t['mfcc'][i],'o-');axs2[0].set(xlabel='c0–c12',ylabel='MFCC',title='DCT-II ortho → MFCC13')
    im=axs2[1].imshow(t['mfcc'][t['indices']].T,aspect='auto',origin='lower');fig2.colorbar(im,ax=axs2[1],label='MFCC');axs2[1].set(xlabel='Stable frame',ylabel='Coefficient',title='MFCC matrix trước scaler/suppression')
    return fig,fig2

def training_arrays(result,c):
    ids=set(result['model']['train_ids']);rr=[r for r in dataset(c) if r['file_id'] in ids]
    aa=[feature(load_audio(ROOT/r['relative_path'])[0],result['model'],result['meta'],c)[0] for r in rr]
    return rr,aa

def scaling(inp,r,c):
    _,aa=training_arrays(r,c);raw=np.vstack(aa);scaled=r['model']['scaler'].transform(raw);q=r['model']['scaler'].transform(r['features']);fig,axs=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    axs[0].boxplot(raw,showfliers=False);axs[1].boxplot(scaled,showfliers=False)
    axs[0].set(title='Train frames trước scaler',xlabel='Coefficient (1=c0)',ylabel='Raw MFCC');axs[1].set(title='Cùng train frames sau scaler',xlabel='Coefficient (1=c0)',ylabel='Standardized MFCC')
    axs[2].plot(r['features'].mean(0),'o-',label='query raw');axs[2].plot(q.mean(0),'o-',label='scaled');z=q.copy();z[:,0]=0;axs[2].plot(z.mean(0),'s--',label='suppress c0');axs[2].legend();axs[2].set(xlabel='c0–c12',ylabel='Feature coordinate',title='Query: không fit scaler')
    return fig

def c0_gain(inp,r,c):
    fig,axs=plt.subplots(1,3,figsize=(15,4),layout='constrained');s=r['segment'];idx=r['region']['indices'];i=int(idx[len(idx)//2])
    for gain in [.5,1.,2.]:
        t=frontend.mfcc_trace(inp['clean'][s.start:s.end]*gain,dsp(c));scaled=r['model']['scaler'].transform(t['mfcc'][idx]);after=scaled.copy();after[:,0]=0
        axs[0].plot(t['logmel'][:,i],label=f'g={gain}');axs[1].plot(t['mfcc'][idx].mean(0),'o-',label=f'g={gain}');axs[2].plot(after.mean(0),'o-',label=f'g={gain}')
    for ax,title,xlabel in zip(axs,['Log-Mel cùng crop/grid','MFCC13: chủ yếu c0 dịch chuyển','Scale → đặt c0=0'],['Mel bin','c0–c12','c0–c12']):ax.set(title=title,xlabel=xlabel,ylabel='Feature value');ax.legend()
    return fig

def hard_matching(inp,r,c):
    t=matching_costs(r['model'],r['features']);d=t['frame_distances'];k=d.shape[-1];fig,axs=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    im=axs[0].imshow(d.reshape(len(d),-1),aspect='auto',origin='lower');fig.colorbar(im,ax=axs[0],label='Squared Euclidean (MFCC13, scaled,c0=0)')
    for i,l in enumerate(LABELS):
        nearest=np.argmin(d[:,i,:],axis=1)+i*k;axs[0].plot(nearest,np.arange(len(d)),'.',color='white',markersize=3)
        if i:axs[0].axvline(i*k-.5,c='white',lw=1)
    axs[0].set(xticks=[i*k+(k-1)/2 for i in range(5)],xticklabels=LABELS,xlabel=f'Class groups · {k} centroids/class',ylabel='Query frame',title='Nearest centroid/frame/class: chấm trắng')
    axs[1].plot(LABELS,t['mean_euclidean'],'o-',label='Vector trung bình: Euclidean');axs[1].plot(LABELS,t['hard_squared'],'s-',label='Từng khung: khoảng cách bình phương');axs[1].legend(fontsize=8);axs[1].set(xlabel='Nguyên âm',ylabel='Khoảng cách (khác đơn vị)',title='Cùng chuẩn hóa, xử lý c0 và tâm cụm')
    return fig

def required_figures(inp, results, c):
    """Whole-dataset overview; input-signal analysis only for an explicit WAV."""
    from .overview import train_test_records

    task = c['task']
    official = dict(c, result_set='official')
    best = best_baseline(task, official)
    final = registry(c)['final'][task]
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), layout='constrained')
    fig.canvas.manager.set_window_title(task.upper() + ' · Kết quả Train/Test')
    fig.suptitle(task.upper() + ' · Kết quả Train/Test đã lưu', fontsize=16)
    name = best if task == 'bt1' else 'baseline_mfcc_1'
    model, _ = load_model(c, name, all_train=True)
    ax = axes[0, 0]
    for label, mu in zip(LABELS, model['centers'][:, 0]):
        if task == 'bt1':
            n = len(mu)
            ax.plot(np.arange(n // 2 + 1) * dsp(c)['audio']['sample_rate'] / n,
                    mu[:n // 2 + 1], label='/' + label + '/')
        else:
            ax.plot(np.arange(13), mu, 'o-', ms=3, label='/' + label + '/')
    ax.set(title='Năm vector nguyên âm · ' + method_label(name) + '\nMô hình học từ toàn bộ Train',
           xlabel='Tần số (Hz)' if task == 'bt1' else 'Hệ số c0–c12',
           ylabel='Độ lớn FFT' if task == 'bt1' else 'MFCC')
    ax.legend(ncol=5, fontsize=9)
    ax.grid(alpha=.2)
    rows = train_test_records(task, c, include_cv=False)
    x = np.arange(len(rows))
    ax = axes[0, 1]
    for offset, key, label, color in [(-.19, 'train_accuracy_pct', 'Train (đã fit)', '#94a3b8'),
                                     (.19, 'test_accuracy_pct', 'Test', '#0f766e')]:
        values = [r[key] for r in rows]
        bars = ax.bar(x + offset, values, width=.38, label=label, color=color)
        ax.bar_label(bars, labels=[f'{v:.1f}' for v in values], fontsize=8, padding=2, rotation=90)
    labels = (['512', '1024', '2048', '512 + L2\nNhóm'] if task == 'bt1' else
              ['K1\nCơ bản', 'K2', 'K3', 'K4', 'K5', 'Hard K2\nNhóm'])
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 119), ylabel='Accuracy (%)',
           xlabel='NFFT · FFT thô và L2' if task == 'bt1' else 'MFCC13 · K2–5 nâng cao theo đề',
           title='Khảo sát và so sánh tất cả phương pháp')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    for ax, name, role in zip(axes[1], [best, final], ['Tốt nhất theo đề', 'Phương án nhóm']):
        stats = summary(name, official)
        full = np.array(stats['confusion_counts'])
        if full[:, 5].any():
            raise ValueError('Có dự đoán lỗi ngoài 5 nhãn; cần thể hiện cột lỗi trong confusion matrix')
        counts = full[:, :5]
        ax.imshow(counts, cmap='Blues', vmin=0, vmax=max(counts.max(), 1))
        off = counts.copy()
        np.fill_diagonal(off, 0)
        diagonal = np.diag(counts)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, str(counts[i, j]), ha='center', va='center',
                        color='white' if counts[i, j] > counts.max() / 2 else 'black')
                color = ('limegreen' if i == j and counts[i, j] == diagonal.max() else
                         'crimson' if i != j and off.max() > 0 and counts[i, j] == off.max() else None)
                if color:
                    ax.add_patch(Rectangle((j - .48, i - .48), .96, .96, fill=False, ec=color, lw=2))
        ax.set(xticks=range(5), xticklabels=LABELS, yticks=range(5), yticklabels=LABELS,
               xlabel='Nhãn dự đoán', ylabel='Nhãn thật',
               title=role + ' · Test · ' + method_label(name) +
                     f"\n{round(stats['accuracy'] * stats['n_samples'])}/{stats['n_samples']} · "
                     'xanh: đúng nhiều nhất; đỏ: nhầm nhiều nhất')
    figures = [('01_ket_qua_tong_hop', fig)]
    if c.get('show_cv'):
        figures.append(('02_cv_bo_sung', parameter_grid(task, dict(c, result_set='development'))))
    if inp is not None:
        figures.extend([('query_segmentation', segmentation(inp, results[-1], c)),
                        ('query_distances', scores(results))])
        if c['show_intermediate']:
            figures.extend([('query_spectrogram', spectrogram(inp, results[-1], c)),
                            ('query_framing', framing(inp, results[-1], c))])
            if task == 'bt1':
                figures.append(('query_fft', fft_sampling(inp, results[-1], c)))
            else:
                for i, detail in enumerate(mfcc_steps(inp, results[-1], c)):
                    figures.append((f'query_mfcc_{i + 1}', detail))
    return figures

def export(fig,c,name):
    if c['save_figures']:
        folder=ROOT/c['output_dir']/c['task']/'figures';folder.mkdir(parents=True,exist_ok=True)
        for ext in ['png','svg']:
            path = folder / (name + '.' + ext)
            fig.savefig(path, dpi=160, bbox_inches='tight')
            print(f'Xuất hình thành công: {display_path(path)}')
