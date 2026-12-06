"""Compare delivered Hard and assignment K-means on locked speaker folds.

Run from the repository root:
PYTHONPATH=src preflight/.venv/bin/python scripts/bt2_compare_k.py
Only training WAVs are read. Existing compatible fold models are reused.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from bt2_targeted_refinement import costs
from xltn.artifacts import digest, read_csv, read_json, sha256, write_csv, write_json
from xltn.data import load_audio, load_folds, read_manifest
from xltn.evaluation import export_evaluation, prediction
from xltn.vowels import frontend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=Path('experiments/bt2/hard_vs_kmeans_k2_k5'))
    args = parser.parse_args()
    out = args.output
    if out.exists():
        raise FileExistsError(f'Use a new output directory: {out}')
    source = Path('experiments/bt1_bt2/final')
    prior = Path('experiments/bt2/targeted_refinement')
    manifest = Path('preflight/manifests/train_vowels.csv')
    fold_path = Path('preflight/manifests/proposed_vowel_folds.csv')
    rows = read_manifest(manifest, Path.cwd())
    folds = load_folds(fold_path, rows)
    policies = read_json(source / 'boundary/fold_calibration.json')
    dsp = read_json('configs/vowels/dsp.json')
    audio = {r['file_id']: load_audio(r['relative_path'])[0] for r in rows}
    labels = list('aeiou')
    cache, results, records_by_name, events = {}, [], {}, []
    checks = dict(recomputed_saved_predictions=0, native_hard_parity=0)

    def arrays(spec):
        key = digest(spec)
        if key not in cache:
            config = dict(family='mfcc', frontend='H1', region='middle', frontend_spec=spec)
            cache[key] = [frontend.features(audio[r['file_id']], config, dsp)[0] for r in rows]
        return cache[key]

    # Raw mean is the delivered assignment baseline. c0 Hard is the delivered
    # improvement. c0 mean isolates scoring using exactly the same centroids.
    with threadpool_limits(limits=1):
        for k in (2, 3, 4, 5):
            for policy in ('raw', 'c0'):
                config = dict(family='mfcc', frontend='H1', region='middle', k=k)
                if policy == 'c0':
                    config.update(standardize=True, suppress_c0=True, framewise=True)
                names = [('kmeans', 'mean')] if policy == 'raw' else [('hard', 'hard'), ('matched_mean', 'mean')]
                predictions = {name: [] for name, _ in names}
                for f in range(5):
                    spec = policies[str(f)]['selected']['spec']
                    aa = arrays(spec)
                    train = [i for i, r in enumerate(rows) if folds[r['file_id']] != f]
                    valid = [i for i, r in enumerate(rows) if folds[r['file_id']] == f]
                    train_ids = {rows[i]['file_id'] for i in train}
                    assert set(policies[str(f)]['fit_ids']) <= train_ids
                    model_path = (source / f'oof/baseline_mfcc_{k}/fold{f}.pkl'
                                  if policy == 'raw' else prior / f'models/c0_K{k}/fold{f}.pkl')
                    if model_path.exists():
                        model = pickle.loads(model_path.read_bytes())
                        if policy == 'c0':
                            assert model['refinement_spec'] == spec
                        action = 'reused'
                    else:
                        assert policy == 'c0'
                        model = frontend.fit([rows[i] for i in train], [aa[i] for i in train], config)
                        model['refinement_spec'] = spec
                        model_path = out / f'models/c0_K{k}/fold{f}.pkl'
                        model_path.parent.mkdir(parents=True, exist_ok=True)
                        model_path.write_bytes(pickle.dumps(model))
                        action = 'new_train_only_fit'
                    assert model['config'] == config
                    assert set(model['train_ids']) == train_ids
                    assert model['labels'] == labels and model['centers'].shape == (5, k, 13)
                    if policy == 'c0':
                        assert set(model['scaler_fit_ids']) == train_ids
                        stack = np.vstack([aa[i] for i in train])
                        np.testing.assert_allclose(model['scaler'].mean_, stack.mean(0), atol=1e-10)
                        np.testing.assert_allclose(model['scaler'].var_, stack.var(0), atol=1e-10)
                        assert np.all(model['centers'][:, :, 0] == 0)
                    events.append(dict(k=k, policy=policy, fold=f, action=action,
                                       model=str(model_path), sha256=sha256(model_path)))
                    for i in valid:
                        for name, matching in names:
                            score = costs(model, aa[i], matching)
                            if name != 'matched_mean':
                                np.testing.assert_allclose(score, frontend.scores(model, aa[i]), atol=1e-10)
                                checks['native_hard_parity'] += name == 'hard'
                            predictions[name].append(prediction(rows[i], score, labels, f, f'{name}_K{k}'))
                for name, _ in names:
                    run_id = f'{name}_K{k}'
                    records = predictions[name]
                    metrics = export_evaluation(out / run_id, records, labels)
                    assert metrics['n_samples'] == 140 and metrics['failure_count'] == 0
                    saved_path = (source / f'oof/baseline_mfcc_{k}/predictions.csv'
                                  if name == 'kmeans' else prior / f'clean/c0_{"hard" if name == "hard" else "mean"}_K{k}/predictions.csv')
                    if saved_path.exists():
                        saved = {r['file_id']: r['pred_label_id'] for r in read_csv(saved_path)}
                        assert saved == {r['file_id']: r['pred_label_id'] for r in records}
                        checks['recomputed_saved_predictions'] += len(records)
                    summary = dict(method=name, k=k, correct=sum(r['correct'] for r in records),
                                   accuracy_pct=100 * metrics['accuracy'], macro_f1=metrics['macro_f1'],
                                   fold_mean_pct=100 * metrics['fold_accuracy_mean'],
                                   fold_sample_sd_pct=100 * metrics['fold_accuracy_sample_sd'])
                    summary.update({f'fold{f}_correct': round(m['accuracy'] * m['n_samples'])
                                    for f, m in metrics['fold_metrics'].items()})
                    results.append(summary)
                    records_by_name[run_id] = {r['file_id']: r for r in records}
                    print(f'{run_id}: {summary["correct"]}/140; {summary["accuracy_pct"]:.2f}%; '
                          f'fold {summary["fold_mean_pct"]:.2f} +/- {summary["fold_sample_sd_pct"]:.2f}%', flush=True)
    pairs = []
    for k in (2, 3, 4, 5):
        hard = records_by_name[f'hard_K{k}']
        for base in ('kmeans', 'matched_mean'):
            other = records_by_name[f'{base}_K{k}']
            pairs.append(dict(k=k, baseline=base,
                              hard_gained=sum(hard[i]['correct'] and not other[i]['correct'] for i in hard),
                              hard_lost=sum(other[i]['correct'] and not hard[i]['correct'] for i in hard)))
    write_csv(out / 'summary.csv', results)
    write_csv(out / 'paired_changes.csv', pairs)
    write_json(out / 'verification.json', dict(**checks, official_test_audio_reads=0,
               train_files=len(rows), train_speakers=len({r['speaker_id'] for r in rows}),
               manifest_sha256=sha256(manifest), folds_sha256=sha256(fold_path),
               runner_sha256=sha256(__file__), model_events=events,
               hard_definition='StandardScaler -> zero c0 -> KMeans -> mean framewise nearest-centroid squared distance',
               kmeans_definition='raw MFCC -> KMeans -> nearest centroid to utterance mean',
               matched_mean_definition='same Hard scaler/c0/centroids; nearest centroid to utterance mean',
               note='Development OOF only; existing fold-local boundary calibration; seed42 n_init10; no default changes'))
    text = ['# BT2: Hard và K-means, K = 2–5', '',
            'Kiểm định chéo 5 fold tách người nói, 140 WAV / 28 người thuộc train. '
            'Không đọc WAV official test. Mỗi K là số centroid cho từng nguyên âm. '
            'Dùng MFCC13, Histogram H1, vùng 1/3 giữa và cấu hình phân đoạn đã hiệu chỉnh riêng từng fold.', '',
            'Hard: StandardScaler học trên train của fold, đặt c0 = 0, sau đó tính trung bình '
            'khoảng cách bình phương từ từng frame tới centroid gần nhất. '
            'K-means theo đề: MFCC gốc, khoảng cách từ vector trung bình câu tới centroid gần nhất. '
            'Cả hai đều huấn luyện centroid bằng K-means. '
            'matched_mean là đối chứng giữ nguyên scaler, bỏ c0 và centroid của Hard, chỉ đổi cách chấm điểm.', '',
            '| Phương pháp | K | Đúng / 140 | Accuracy | Macro-F1 | Accuracy fold trung bình ± SD mẫu |',
            '|---|---:|---:|---:|---:|---:|']
    for r in results:
        text.append(f'| {r["method"]} | {r["k"]} | {r["correct"]} | {r["accuracy_pct"]:.2f}% | '
                    f'{r["macro_f1"]:.4f} | {r["fold_mean_pct"]:.2f} ± {r["fold_sample_sd_pct"]:.2f}% |')
    text += ['', 'Trong lượt so sánh này, Hard K2 và K4 cùng đúng 128/140 (91,43%). '
             'Hard K2 dùng ít centroid hơn, SD giữa fold thấp hơn và vẫn là lựa chọn hợp lý để giữ. '
             'K-means theo đề tốt nhất ở K5: 117/140 (83,57%). '
             'Tăng K không bảo đảm tăng accuracy. '
             'Với đối chứng matched_mean, Hard K2 kém 1 mẫu, K3 bằng nhau, K4 và K5 hơn 2 mẫu; '
             'do đó không thể quy toàn bộ chênh lệch với baseline cho cách chấm điểm Hard.', '',
             'Accuracy toàn bộ gộp 140 mẫu khác trung bình accuracy của các fold vì kích thước fold '
             'là 30/30/30/25/25. SD mô tả biến thiên giữa fold, không phải khoảng tin cậy. '
             'Đây là so sánh development, chưa chứng minh khác biệt có ý nghĩa thống kê hoặc khả năng tổng quát hóa trên dữ liệu mới.', '',
             'Dự đoán từng file, confusion matrix và metrics nằm trong thư mục từng phương pháp; '
             'summary.csv tổng hợp kết quả, paired_changes.csv ghi số mẫu Hard sửa đúng/làm sai so với từng đối chứng. '
             'verification.json ghi nguồn mô hình, hash và kiểm tra parity với pipeline hiện hành.']
    (out / 'REPORT.md').write_text('\n'.join(text) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
