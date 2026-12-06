"""Explicitly requested test-set comparison; models fit on train only.

PYTHONPATH=src preflight/.venv/bin/python scripts/bt2_compare_k_test.py
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from xltn.artifacts import read_csv, read_json, sha256, write_csv, write_json
from xltn.data import load_audio, read_manifest
from xltn.evaluation import export_evaluation, prediction
from xltn.vowels import frontend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('experiments/bt2/hard_vs_kmeans_test_k2_k5'))
    out = parser.parse_args().output
    if out.exists():
        raise FileExistsError(f'Use a new output directory: {out}')
    reg = read_json('configs/vowels/delivery_registry.json')
    train = read_manifest(reg['manifest'], Path.cwd())
    test = read_csv(reg['test_manifest'])
    assert sha256(reg['test_manifest']) == reg['test_manifest_sha256']
    assert len(train) == 140 and len(test) == 70
    assert not ({r['speaker_id'] for r in train} & {r['speaker_id'] for r in test})
    assert not ({r['sha256'] for r in train} & {r['sha256'] for r in test})
    for r in test:
        assert sha256(r['relative_path']) == r['sha256']
    dsp = read_json(reg['dsp'])
    hard_entry = reg['methods']['mfcc_suppress_c0']
    spec = hard_entry['all_train']['detector_spec']
    hard_config = hard_entry['config']
    test_audio = {r['file_id']: load_audio(r['relative_path'])[0] for r in test}
    train_arrays = None
    summary, events = [], []
    checked = 0
    # Fix the complete K2–5 grid and existing feature/scoring definitions before
    # examining any new test predictions. No selection changes the delivery.
    with threadpool_limits(limits=1):
        for k in (2, 3, 4, 5):
            for name in ('kmeans', 'hard'):
                entry = reg['methods'][f'baseline_mfcc_{k}'] if name == 'kmeans' else hard_entry
                config = dict(entry['config'], k=k)
                detector = entry['all_train']['detector_spec']
                assert detector == spec
                if name == 'kmeans' or k == hard_config['k']:
                    slot = entry['all_train']
                    model_path = Path(slot['path'])
                    assert sha256(model_path) == slot['sha256']
                    model = pickle.loads(model_path.read_bytes())
                    action = 'reused_all_train_model'
                else:
                    if train_arrays is None:
                        train_arrays = [frontend.features(load_audio(r['relative_path'])[0],
                                        dict(hard_config, frontend_spec=spec), dsp)[0] for r in train]
                    model = frontend.fit(train, train_arrays, config)
                    model_path = out / f'models/hard_K{k}.pkl'
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    model_path.write_bytes(pickle.dumps(model))
                    action = 'new_all_train_fit'
                assert model['config'] == config
                assert set(model['train_ids']) == {r['file_id'] for r in train}
                if name == 'hard':
                    assert set(model['scaler_fit_ids']) == set(model['train_ids'])
                    assert np.all(model['centers'][:, :, 0] == 0)
                run_id = f'{name}_K{k}'
                records, native = [], []
                for row in test:
                    a, _ = frontend.features(test_audio[row['file_id']], dict(config, frontend_spec=detector), dsp)
                    score = frontend.scores(model, a)
                    records.append(prediction(row, score, reg['labels'], 'test', run_id))
                    native.append(dict(file_id=row['file_id'], **dict(zip(reg['labels'], map(float, score)))))
                metrics = export_evaluation(out / run_id, records, reg['labels'])
                write_csv(out / run_id / 'native_scores.csv', native)
                assert metrics['n_samples'] == 70 and metrics['failure_count'] == 0
                if name == 'kmeans' or k == hard_config['k']:
                    saved = {r['file_id']: r['pred_label_id'] for r in read_csv(entry['official_predictions'])}
                    assert saved == {r['file_id']: r['pred_label_id'] for r in records}
                    checked += len(records)
                result = dict(method=name, k=k, correct=sum(r['correct'] for r in records),
                              total=70, accuracy_pct=100 * metrics['accuracy'], macro_f1=metrics['macro_f1'])
                summary.append(result)
                events.append(dict(method=run_id, action=action, path=str(model_path), sha256=sha256(model_path)))
                print(f'{run_id}: {result["correct"]}/70 = {result["accuracy_pct"]:.2f}%; '
                      f'Macro-F1={result["macro_f1"]:.4f}', flush=True)
    write_csv(out / 'summary.csv', summary)
    write_json(out / 'verification.json', dict(scope='user-requested official test comparison',
               train_files=140, test_files=70, train_speakers=len({r['speaker_id'] for r in train}),
               test_speakers=len({r['speaker_id'] for r in test}), speaker_overlap=[], content_overlap=[],
               fit_on_test=False, recomputed_saved_predictions=checked, models=events,
               train_manifest_sha256=sha256(reg['manifest']), test_manifest_sha256=sha256(reg['test_manifest']),
               runner_sha256=sha256(__file__), frontend_spec=spec, hard_config=hard_config,
               default_changed=False, note='Single fixed K grid; observed test results are descriptive, not untouched validation.'))
    lines = ['# BT2: so sánh trên tập TEST', '',
             'Mô hình học từ 140 WAV / 28 người train; đánh giá trên 70 WAV / 14 người test. '
             'Không giao người nói hoặc nội dung WAV. K là số centroid cho mỗi nguyên âm. '
             'Giữ nguyên Histogram H1 và MFCC13 ở 1/3 giữa của pipeline đã bàn giao.', '',
             'K-means theo đề: MFCC gốc, lấy khoảng cách từ trung bình frame tới centroid gần nhất. '
             'Hard: StandardScaler học trên train, đặt c0 = 0, rồi lấy trung bình khoảng cách '
             'bình phương từ từng frame tới centroid gần nhất. Cả hai đều dùng K-means để học centroid '
             '(random_state=42, n_init=10). Vì có khác biệt tiền xử lý, chênh lệch không chỉ do cách chấm điểm.', '',
             '| K | Hard đúng / 70 | Hard accuracy | Hard Macro-F1 | K-means đúng / 70 | K-means accuracy | K-means Macro-F1 |',
             '|---:|---:|---:|---:|---:|---:|---:|']
    for k in (2, 3, 4, 5):
        h = next(r for r in summary if r['method'] == 'hard' and r['k'] == k)
        b = next(r for r in summary if r['method'] == 'kmeans' and r['k'] == k)
        lines.append(f'| {k} | {h["correct"]} | {h["accuracy_pct"]:.2f}% | {h["macro_f1"]:.4f} | '
                     f'{b["correct"]} | {b["accuracy_pct"]:.2f}% | {b["macro_f1"]:.4f} |')
    lines += ['', 'Mỗi phương pháp có predictions.csv, native_scores.csv, metrics.json và confusion_counts.csv. '
              'verification.json ghi nguồn/hash mô hình và kiểm tra kết quả cũ. '
              'Các K được chấm trên cùng một tập test; đây không phải các lần lặp ngẫu nhiên để tính SD. '
              'Không tự thay phương án mặc định dựa trên bảng test này.']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
