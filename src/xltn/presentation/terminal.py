"""Readable terminal delivery; saved dataset evaluation and real single-WAV inference."""
import re,unicodedata
from .runtime import *

def bordered(headers,rows):
    def width(x):return sum(0 if unicodedata.combining(k) else 2 if unicodedata.east_asian_width(k) in 'WF' else 1 for k in re.sub(r'\x1b\[[0-9;]*m','',str(x)))
    data=[[str(x) for x in r] for r in [headers,*rows]];sizes=[max(width(r[i]) for r in data) for i in range(len(headers))]
    def line(a,b,c):print(a+b.join('─'*(n+2) for n in sizes)+c)
    line('┌','┬','┐')
    for i,row in enumerate(data):
        print('│ '+' │ '.join(v+' '*(n-width(v)) for v,n in zip(row,sizes))+' │')
        if i==0:line('├','┼','┤')
    line('└','┴','┘')

def print_confusion(method,c):
    s=summary(method,c);a=np.array(s['confusion_counts']);diagonal=np.diag(a[:,:5]);off=a[:,:5].copy();np.fill_diagonal(off,0)
    from .overview import method_label
    print('\nMA TRẬN NHẦM LẪN ·',method_label(method),'· hàng=thật,cột=dự đoán')
    rows=[]
    for i,l in enumerate(LABELS):
        cells=[]
        for j,value in enumerate(a[i]):
            mark='★' if i==j and value==diagonal.max() else '!' if j<5 and i!=j and off.max()>0 and value==off.max() else ''
            cells.append(str(value)+mark)
        rows.append([l,*cells])
    bordered(['Thật / Dự đoán',*LABELS,'Lỗi'],rows)
    best=[LABELS[i] for i,v in enumerate(diagonal) if v==diagonal.max()]
    mistakes=[f'/{LABELS[i]}/→/{LABELS[j]}/' for i in range(5) for j in range(5) if i!=j and off.max()>0 and a[i,j]==off.max()]
    print('★ Đúng nhiều nhất:',', '.join(best),f'({diagonal.max()} lần); ! Sai nhiều nhất:',', '.join(mistakes) or 'không có',f'({off.max()} lần). Giữ tất cả đồng hạng.')

def report(c,inp,results):
    from .overview import method_label,method_level,task_methods,train_test_records
    task=c['task'];official=c['result_set']=='official';scope='TẬP KIỂM THỬ' if official else 'KIỂM ĐỊNH CHÉO THEO NGƯỜI NÓI'
    names=task_methods(task);final=registry(c)['final'][task];best=best_baseline(task,c)
    print(f"\n{task.upper()} · NHẬN DẠNG NGUYÊN ÂM · {scope}")
    print('Phương pháp cơ sở: phân đoạn Histogram, lấy 1/3 giữa của vùng nguyên âm.')
    print('BT1 không có thuật toán nâng cao riêng trong đề; NFFT là khảo sát bắt buộc.' if task=='bt1' else 'Cơ bản: Mean K1. Nâng cao theo đề: K-means K2–5. Cải tiến của nhóm: chuẩn hóa, bỏ c0 và Hard K2.')
    train=dataset(c);test=read_csv(ROOT/registry(c)['test_manifest'])
    expected=read_json(ROOT/'experiments/bt1_bt2/final/dataset_split_audit.json')['assignment_expected']
    print(f"Dữ liệu thực tế: huấn luyện {len(train)} file/{len({r['speaker_id'] for r in train})} người; kiểm thử {len(test)} file/{len({r['speaker_id'] for r in test})} người.")
    print(f"Đề mô tả: train {expected['train_files']} file/{expected['train_speakers']} người; test {expected['test_files']} file/{expected['test_speakers']} người. Giữ nguyên dữ liệu được cấp.")
    print('\n1. SO SÁNH HUẤN LUYỆN, KIỂM ĐỊNH CHÉO VÀ KIỂM THỬ')
    rows=train_test_records(task,c)
    bordered(['Mức','Phương pháp','Train đúng/N (%)','CV đúng/N (%)','Test đúng/N (%)'],[
        [z['level'],z['method'],f"{z['train_correct']} ({z['train_accuracy_pct']:.2f})",f"{z['cv_correct']} ({z['cv_accuracy_pct']:.2f})",f"{z['test_correct']} ({z['test_accuracy_pct']:.2f})"] for z in rows])
    folds={r['fold_id'] for r in saved_predictions(final,dict(c,result_set='development'))}
    print(f'Train: chấm trên chính dữ liệu đã huấn luyện. CV: {len(folds)} lượt tách người nói, mọi bước học chỉ dùng phần huấn luyện của lượt đó.')
    print('Test: tập kiểm thử riêng, chỉ áp dụng mô hình đã học. Điểm Train không phải ước lượng khả năng tổng quát hóa.')
    print('\n2. KHẢO SÁT THEO ĐỀ · '+scope)
    headers=['NFFT','Số chiều','Bước tần số'] if task=='bt1' else ['K','Số hệ số','Số vector mẫu']
    data=[]
    for value,name,m in grid(task,c):
        cfg=registry(c)['methods'][name]['config']
        dims=[value,cfg['nfft'],f"{dsp(c)['audio']['sample_rate']/value:.2f} Hz"] if task=='bt1' else [value,dsp(c)['mfcc']['n_mfcc'],len(LABELS)*cfg['k']]
        data.append([*dims,f"{round(m['accuracy']*m['n_samples'])}/{m['n_samples']}",f"{100*m['accuracy']:.2f}%"])
    bordered([*headers,'Đúng/tổng','Accuracy'],data)
    print('\n3. ĐỐI CHIẾU PHƯƠNG PHÁP · '+scope)
    for before in list(dict.fromkeys([best]+(['baseline_mfcc_1','baseline_mfcc_2'] if task=='bt2' else []))):
        pair=comparison(c,before);a,b=pair['baseline_metrics'],pair['final_metrics']
        bordered(['Phương pháp','Accuracy','Macro-F1'],[[method_label(before),f"{100*a['accuracy']:.2f}%",f"{a['macro_f1']:.4f}"],[method_label(final),f"{100*b['accuracy']:.2f}%",f"{b['macro_f1']:.4f}"]])
        print(f"Sửa đúng {pair['gained']} file; sai thêm {pair['lost']} file; chênh lệch {pair['delta_pp']:+.2f} điểm phần trăm.")
    print('\n4. MA TRẬN NHẦM LẪN VÀ RECALL TỪNG NGUYÊN ÂM · '+scope)
    for name in [best,final]:print_confusion(name,c)
    bordered(['Nguyên âm',method_label(best),method_label(final)],[[l,f"{100*summary(best,c)['per_class_recall'][l]:.2f}%",f"{100*summary(final,c)['per_class_recall'][l]:.2f}%"] for l in LABELS])
    if c['show_all_files']:
        print('\n5. KẾT QUẢ TỪNG FILE · '+scope+' · ✓ đúng, ✗ sai')
        by={name:{r['file_id']:r for r in saved_predictions(name,c)} for name in names};first=by[names[0]]
        assert all(set(z)==set(first) for z in by.values())
        pool=dataset(c)+read_csv(ROOT/registry(c)['test_manifest']);paths={r['file_id']:r['relative_path'] for r in pool}
        headers=[('FFT'+name.rsplit('_',1)[1] if task=='bt1' else ('Cơ bản K1' if name=='baseline_mfcc_1' else 'K-means K'+name.rsplit('_',1)[1])) if name.startswith('baseline') else ('L2 FFT512' if task=='bt1' else 'Hard K2') for name in names]
        table=[]
        for fid in sorted(first):
            truth=first[fid]['true_label_id'];cells=[]
            for name in names:
                r=by[name][fid];assert r['true_label_id']==truth
                cells.append(r['pred_label_id']+(' ✓' if r['status']=='PASS' and r['pred_label_id']==truth else ' ✗'))
            table.append(['/'.join(Path(paths[fid]).parts[-2:]),truth,*cells])
        bordered(['File','Nhãn thật',*headers],table)
    print('\n6. NHẬN DẠNG FILE ÂM THANH ĐANG CHỌN')
    print('File:',inp['path']);print(f"Tần số lấy mẫu {inp['sr']} Hz; {len(inp['audio'])} mẫu; gain={c['gain']}; thêm nhiễu={'có' if c['add_noise'] else 'không'}.")
    bordered(['Phương pháp','Phạm vi học mô hình của file đang chọn'],[
        [method_label(r['method']),
         f"Toàn bộ tập huấn luyện ({len(r['model']['train_ids'])} file)" if r['meta']['fold'] is None else
         f"Kiểm định chéo lượt {int(r['meta']['fold'])+1}; loại nhóm người nói đang xét ({len(r['model']['train_ids'])} file học)"]
        for r in results])
    bordered(['Phương pháp','Nhãn thật','Dự đoán','Đúng/Sai'],[[method_label(r['method']),inp['truth'] or 'Chưa biết',r['prediction']['pred_label_id'],('Đúng' if r['prediction']['correct'] else 'Sai') if inp['truth'] else 'Chưa có nhãn đối chiếu'] for r in results])
    bordered(['Nguyên âm',*[method_label(r['method']) for r in results]],[[l,*[f'{-r["scores"][i]:.4f}' for r in results]] for i,l in enumerate(LABELS)])
    print('Khoảng cách nhỏ hơn cho kết quả phù hợp hơn; các phương pháp có thể dùng đơn vị khoảng cách khác nhau.')
    print('Khi đổi AUDIO_PATH, chương trình tính lại dự đoán cho file đó. Các bảng toàn tập dùng kết quả đã lưu; không huấn luyện lại.')
    pair=comparison(c,best)
    relation='cao hơn' if pair['delta_pp']>0 else 'thấp hơn' if pair['delta_pp']<0 else 'bằng'
    context='tập kiểm thử' if official else 'kiểm định chéo theo người nói'
    print(f"Nhận xét {context}: {method_label(final)} có accuracy {relation} {method_label(best)} ({pair['delta_pp']:+.2f} điểm phần trăm).")
    if not official:print('Nhận xét này chỉ áp dụng cho kiểm định chéo; kết quả kiểm thử được báo riêng trong bảng Train/CV/Test.')
    if task=='bt2':
        print('Chuẩn hóa và bỏ c0 giúp giảm phụ thuộc mức thu nhưng có thể bỏ thông tin hữu ích; so khớp từng khung cũng thay đổi cách tổng hợp đặc trưng. Đây là các giả thuyết, chưa phải kết luận nhân quả từ kết quả đánh giá.')
        print('K-means thuộc phần nâng cao của đề; tên “cải tiến” chỉ phương án nghiên cứu, không bảo đảm accuracy cao hơn.')
    else:
        accuracies={s['accuracy'] for _,_,s in grid(task,c)}
        print('Chuẩn hóa L2 giảm ảnh hưởng biên độ lên khoảng cách phổ. Tăng NFFT làm dày lưới tần số.')
        if len(accuracies)==1:print(f'Các NFFT được khảo sát đang có cùng accuracy trên {context}.')

def run(task,**overrides):
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--audio');parser.add_argument('--parameter',type=int);parser.add_argument('--gain',type=float);parser.add_argument('--noise',action='store_true',default=None);parser.add_argument('--no-noise',action='store_false',dest='noise',default=None);parser.add_argument('--snr',type=float);parser.add_argument('--seed',type=int);parser.add_argument('--truth');parser.add_argument('--results',choices=['official','development']);parser.add_argument('--mode',choices=['baseline','improved','compare']);parser.add_argument('--no-figures',action='store_true');parser.add_argument('--no-save',action='store_true');parser.add_argument('--no-all-files',action='store_true');parser.add_argument('--output');args=parser.parse_args()
    mapping=dict(audio_path=args.audio,gain=args.gain,add_noise=args.noise,snr_db=args.snr,noise_seed=args.seed,true_label=args.truth,result_set=args.results,mode=args.mode,output_dir=args.output)
    if args.parameter is not None:mapping['baseline_fft_nfft' if task=='bt1' else 'baseline_mfcc_k']=args.parameter
    overrides.update({k:v for k,v in mapping.items() if v is not None})
    if args.no_figures:overrides['show_figures']=False
    if args.no_save:overrides['save_figures']=False
    if args.no_all_files:overrides['show_all_files']=False
    c=load_config(task,overrides);inp,results=infer(c);report(c,inp,results)
    from xltn.artifacts import write_csv
    folder=ROOT/c['output_dir']/task;folder.mkdir(parents=True,exist_ok=True)
    write_csv(folder/'query_predictions.csv',[dict(r['prediction'],scope=r['meta']['scope']) for r in results])
    write_json(folder/'query_details.json',dict(audio=inp['path'],gain=c['gain'],noise=c['add_noise'],result_set=c['result_set'],retrained=False,results=[dict(method=r['method'],scope=r['meta']['scope'],scores=r['scores'].tolist(),diagnostics=r['diagnostics']) for r in results]))
    if c['show_figures'] or c['save_figures']:
        from .plots import required_figures,export
        import matplotlib.pyplot as plt
        figures=required_figures(inp,results,c)
        for name,fig in figures:export(fig,c,name)
        if c['show_figures']:plt.show()
        else:
            for _,fig in figures:plt.close(fig)
    return inp,results
