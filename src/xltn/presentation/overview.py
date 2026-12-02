"""Display names and saved train/CV/test comparisons for the teaching deliverables."""
from .runtime import *

TRAIN_RESULTS=ROOT/'experiments/bt1_bt2/final/training'

def method_label(name):
    if name.startswith('baseline_fft_'):return 'FFT '+name.rsplit('_',1)[1]+' · phổ thô'
    if name=='baseline_mfcc_1':return 'MFCC trung bình K1'
    if name.startswith('baseline_mfcc_'):return 'MFCC K-means K'+name.rsplit('_',1)[1]
    return {'fft_utterance_l2':'FFT512 · L2 phát âm/lớp','mfcc_suppress_c0':'Scale + bỏ c0 + Hard K2'}[name]

def method_level(name):
    if name.startswith('baseline_fft_'):return 'Cơ bản / khảo sát NFFT'
    if name=='baseline_mfcc_1':return 'Cơ bản'
    if name.startswith('baseline_mfcc_'):return 'Nâng cao theo đề'
    return 'Cải tiến của nhóm'

def task_methods(task):
    return ([f'baseline_fft_{n}' for n in [512,1024,2048]]+['fft_utterance_l2'] if task=='bt1'
            else [f'baseline_mfcc_{k}' for k in [1,2,3,4,5]]+['mfcc_suppress_c0'])

def training_summary(name,c=None):
    entry=registry(c)['methods'][name];folder=TRAIN_RESULTS/name;guard=read_json(folder/'evaluation_guard.json')
    expected=dict(checkpoint_sha256=entry['all_train']['sha256'],manifest_sha256=registry(c)['manifest_sha256'],
        frontend_spec=entry['all_train']['detector_spec'],dsp_sha256=registry(c)['dsp_sha256'])
    if guard!=expected:raise ValueError('Kết quả huấn luyện không tương thích với mô hình hiện tại')
    rows=read_csv(folder/'predictions.csv');m=aggregate_folds(rows,LABELS)
    if m!=read_json(folder/'metrics.json'):raise ValueError('Thống kê huấn luyện không khớp dự đoán')
    return m

def train_test_records(task,c=None):
    data=[]
    for name in task_methods(task):
        a=training_summary(name,c);b=summary(name,dict(c or {},result_set='development'));d=summary(name,dict(c or {},result_set='official'))
        data.append(dict(level=method_level(name),method=method_label(name),method_id=name,
            train_correct=f"{round(a['accuracy']*a['n_samples'])}/{a['n_samples']}",train_accuracy_pct=100*a['accuracy'],
            cv_correct=f"{round(b['accuracy']*b['n_samples'])}/{b['n_samples']}",cv_accuracy_pct=100*b['accuracy'],
            test_correct=f"{round(d['accuracy']*d['n_samples'])}/{d['n_samples']}",test_accuracy_pct=100*d['accuracy'],test_macro_f1=d['macro_f1']))
    return data
