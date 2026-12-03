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
    folder = TRAIN_RESULTS / name
    rows=read_csv(folder/'predictions.csv');m=aggregate_folds(rows,LABELS)
    if m!=read_json(folder/'metrics.json'):raise ValueError('Thống kê huấn luyện không khớp dự đoán')
    return m

def train_test_records(task, c=None, include_cv=True):
    data = []
    for name in task_methods(task):
        train = training_summary(name, c)
        test = summary(name, dict(c or {}, result_set='official'))
        record = dict(level=method_level(name), method=method_label(name), method_id=name,
                      train_correct=f"{round(train['accuracy'] * train['n_samples'])}/{train['n_samples']}",
                      train_accuracy_pct=100 * train['accuracy'])
        if include_cv:
            cv = summary(name, dict(c or {}, result_set='development'))
            record.update(cv_correct=f"{round(cv['accuracy'] * cv['n_samples'])}/{cv['n_samples']}",
                          cv_accuracy_pct=100 * cv['accuracy'])
        record.update(test_correct=f"{round(test['accuracy'] * test['n_samples'])}/{test['n_samples']}",
                      test_accuracy_pct=100 * test['accuracy'], test_macro_f1=test['macro_f1'])
        data.append(record)
    return data


def prediction_records(task, split, c):
    """Combine every saved method into one row per manifest file, without audio I/O."""
    manifest = dataset(c) if split == 'train' else read_csv(ROOT / registry(c)['test_manifest'])
    expected = {r['file_id']: r for r in manifest}
    if len(expected) != len(manifest):
        raise ValueError('Manifest có file_id trùng')
    tables = {}
    for name in task_methods(task):
        rows = (read_csv(TRAIN_RESULTS / name / 'predictions.csv') if split == 'train'
                else saved_predictions(name, dict(c, result_set='official')))
        table = {r['file_id']: r for r in rows}
        if len(table) != len(rows) or set(table) != set(expected):
            raise ValueError(f'{name}: prediction table thiếu hoặc trùng file')
        for fid, row in table.items():
            if row['true_label_id'] != expected[fid]['label_id'] or row['speaker_id'] != expected[fid]['speaker_id']:
                raise ValueError(f'{name}: nhãn/người nói không khớp manifest: {fid}')
            if row['status'] != 'PASS' or row['pred_label_id'] not in LABELS:
                raise ValueError(f'{name}: dự đoán không hợp lệ: {fid}')
        tables[name] = table
    records = []
    for fid, row in expected.items():
        record = dict(file_id=fid, file_name=row['relative_path'], speaker_id=row['speaker_id'], true_label=row['label_id'])
        for name, table in tables.items():
            prediction = table[fid]['pred_label_id']
            record[name + '_prediction'] = prediction
            record[name + '_result'] = 'Đúng' if prediction == row['label_id'] else 'Sai'
        records.append(record)
    return records


def export_tables(c):
    """Write Excel-compatible UTF-8 CSVs from the saved Train/Test evidence."""
    import csv

    folder = ROOT / c['output_dir'] / c['task']
    folder.mkdir(parents=True, exist_ok=True)
    tables = {split + '_predictions': prediction_records(c['task'], split, c) for split in ['train', 'test']}
    tables['summary'] = train_test_records(c['task'], c, include_cv=c.get('show_cv', False))
    for name, rows in tables.items():
        path = folder / (name + '.csv')
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'Xuất thành công: {display_path(path)} · {len(rows)} bản ghi')
    return tables['summary']
