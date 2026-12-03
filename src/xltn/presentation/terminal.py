"""Readable terminal delivery; saved dataset evaluation and real single-WAV inference."""
import re
import unicodedata
from .runtime import *


def bordered(headers, rows):
    def width(value):
        visible = re.sub(r'\x1b\[[0-9;]*m', '', str(value))
        return sum(0 if unicodedata.combining(char) else
                   2 if unicodedata.east_asian_width(char) in 'WF' else 1 for char in visible)

    data = [[str(value) for value in row] for row in [headers, *rows]]
    sizes = [max(width(row[i]) for row in data) for i in range(len(headers))]

    def line(left, middle, right):
        print(left + middle.join('─' * (size + 2) for size in sizes) + right)

    line('┌', '┬', '┐')
    for i, row in enumerate(data):
        print('│ ' + ' │ '.join(value + ' ' * (size - width(value))
                               for value, size in zip(row, sizes)) + ' │')
        if i == 0:
            line('├', '┼', '┤')
    line('└', '┴', '┘')


def print_confusion(method, c):
    from .overview import method_label

    counts = np.array(summary(method, c)['confusion_counts'])
    diagonal = np.diag(counts[:, :5])
    off = counts[:, :5].copy()
    np.fill_diagonal(off, 0)
    print('\nMA TRẬN NHẦM LẪN ·', method_label(method), '· hàng=thật, cột=dự đoán')
    # Show the error column only when at least one saved prediction failed.
    n_columns = 6 if counts[:, 5].any() else 5
    rows = []
    for i, label in enumerate(LABELS):
        cells = []
        for j, value in enumerate(counts[i, :n_columns]):
            mark = ('★' if i == j and value == diagonal.max() else
                    '!' if j < 5 and i != j and off.max() > 0 and value == off.max() else '')
            cells.append(str(value) + mark)
        rows.append([label, *cells])
    bordered(['Thật / Dự đoán', *LABELS, *(['Lỗi'] if n_columns == 6 else [])], rows)
    best = [LABELS[i] for i, value in enumerate(diagonal) if value == diagonal.max()]
    mistakes = [f'/{LABELS[i]}/→/{LABELS[j]}/' for i in range(5) for j in range(5)
                if i != j and off.max() > 0 and counts[i, j] == off.max()]
    print('★ Đúng nhiều nhất:', ', '.join(best), f'({diagonal.max()} lần); ! Nhầm nhiều nhất:',
          ', '.join(mistakes) or 'không có', f'({off.max()} lần). Giữ tất cả đồng hạng.')


def report(c, inp, results, rows):
    from .overview import method_label

    task = c['task']
    official = dict(c, result_set='official')
    best = best_baseline(task, official)
    final = registry(c)['final'][task]
    train = dataset(c)
    test = read_csv(ROOT / registry(c)['test_manifest'])
    print(f"\n{task.upper()} · NHẬN DẠNG NGUYÊN ÂM · TRAIN / TEST")
    print(f"Huấn luyện: {len(train)} file / {len({r['speaker_id'] for r in train})} người; "
          f"kiểm thử: {len(test)} file / {len({r['speaker_id'] for r in test})} người.")
    print('Histogram có trọng số → vùng 1/3 giữa; khung 30 ms, bước 10 ms, Hamming.')
    if task == 'bt1':
        print('Cơ bản: phổ FFT thô NFFT 512/1024/2048, so khớp Euclidean. Nhóm: FFT512 + L2 phát âm/lớp.')
        print('Đề không có thuật toán nâng cao BT1 riêng ngoài khảo sát NFFT.')
    else:
        print('MFCC13: cơ bản Mean K1; nâng cao theo đề K-means K2–5, so khớp Euclidean.')
        print('Nghiên cứu bổ sung: StandardScaler + bỏ c0 + Hard frame-wise K2.')
    print('\nKHẢO SÁT VÀ SO SÁNH PHƯƠNG PHÁP · kết quả đã lưu')
    bordered(['Mức', 'Phương pháp', 'Train đúng/N', 'Train %', 'Test đúng/N', 'Test %'], [
        [r['level'], r['method'], r['train_correct'], f"{r['train_accuracy_pct']:.2f}",
         r['test_correct'], f"{r['test_accuracy_pct']:.2f}"] for r in rows])
    print('Train chấm trên dữ liệu đã học; Test gồm các người nói riêng. Gain/noise chỉ áp dụng WAV được chọn.')
    if c.get('show_cv'):
        print('\nBỔ SUNG · KIỂM ĐỊNH CHÉO TÁCH NGƯỜI NÓI')
        bordered(['Phương pháp', 'CV đúng/N', 'CV %'], [
            [r['method'], r['cv_correct'], f"{r['cv_accuracy_pct']:.2f}"] for r in rows])
        print('CV phục vụ phát triển; trường hợp tốt nhất theo đề dưới đây được xác định trên Test.')
    print('\nCONFUSION MATRIX TEST · tốt nhất theo đề và phương án nhóm')
    for name in [best, final]:
        print_confusion(name, official)
    pair = comparison(official, best)
    print(f"\nNhận xét: {method_label(final)} so với trường hợp theo đề tốt nhất "
          f"({method_label(best)}): {pair['delta_pp']:+.2f} điểm phần trăm; "
          f"sửa đúng {pair['gained']} file, sai thêm {pair['lost']} file.")
    if task == 'bt1':
        print('L2 giảm ảnh hưởng biên độ; tăng NFFT làm dày lưới tần số, không bảo đảm tăng accuracy.')
    else:
        print('K4 đạt Test cao nhất trong K2–5; Hard K2 là nghiên cứu bổ sung, không tốt hơn K4 trên Test.')
    if inp is None:
        return
    print('\nNHẬN DẠNG WAV ĐƯỢC CHỌN')
    print('File:', inp['path'])
    print(f"{inp['sr']} Hz; {len(inp['audio'])} mẫu; gain={c['gain']}; "
          f"AWGN={str(c['snr_db']) + ' dB' if c['add_noise'] else 'không'}.")
    bordered(['Phương pháp', 'Vùng nguyên âm (s)', 'Vùng 1/3 giữa (s)', 'Mô hình'], [
        [method_label(r['method']),
         f"{r['segment'].start / inp['sr']:.3f}–{r['segment'].end / inp['sr']:.3f}",
         f"{r['region']['nominal_middle_start'] / inp['sr']:.3f}–{r['region']['nominal_middle_end'] / inp['sr']:.3f}",
         'Toàn bộ train' if r['meta']['fold'] is None else f"Loại nhóm người nói · fold {r['meta']['fold']}"]
        for r in results])
    bordered(['Phương pháp', 'Nhãn thật', 'Dự đoán', 'Đúng/Sai'], [
        [method_label(r['method']), inp['truth'] or 'Chưa biết', r['prediction']['pred_label_id'],
         ('Đúng' if r['prediction']['correct'] else 'Sai') if inp['truth'] else 'Chưa có nhãn']
        for r in results])
    bordered(['Nguyên âm', *[method_label(r['method']) for r in results]], [
        [label, *[f"{-r['scores'][i]:.4f}" for r in results]] for i, label in enumerate(LABELS)])
    print('Khoảng cách càng nhỏ càng phù hợp; Hard K2 dùng bình phương khoảng cách, các cách khác dùng Euclidean.')


def run(task, **overrides):
    import argparse
    from .overview import export_tables

    parser = argparse.ArgumentParser(description='Tổng hợp Train/Test đã lưu; nhận dạng thêm khi có --audio.')
    parser.add_argument('--audio')
    parser.add_argument('--parameter', type=int)
    parser.add_argument('--gain', type=float)
    parser.add_argument('--noise', action='store_true', default=None)
    parser.add_argument('--no-noise', action='store_false', dest='noise', default=None)
    parser.add_argument('--snr', type=float)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--truth')
    parser.add_argument('--mode', choices=['baseline', 'improved', 'compare'])
    parser.add_argument('--show-cv', action='store_true')
    parser.add_argument('--intermediate', action='store_true')
    parser.add_argument('--no-figures', action='store_true')
    parser.add_argument('--no-save', action='store_true')
    parser.add_argument('--output')
    args = parser.parse_args()
    mapping = dict(audio_path=args.audio, gain=args.gain, add_noise=args.noise,
                   snr_db=args.snr, noise_seed=args.seed, true_label=args.truth,
                   mode=args.mode, output_dir=args.output)
    if args.parameter is not None:
        mapping['baseline_fft_nfft' if task == 'bt1' else 'baseline_mfcc_k'] = args.parameter
    overrides.update({k: v for k, v in mapping.items() if v is not None})
    for enabled, key, value in [(args.no_figures, 'show_figures', False),
                                (args.no_save, 'save_figures', False),
                                (args.show_cv, 'show_cv', True),
                                (args.intermediate, 'show_intermediate', True)]:
        if enabled:
            overrides[key] = value
    c = load_config(task, overrides)
    inp, results = infer(c)
    rows = export_tables(c)
    report(c, inp, results, rows)
    if inp is not None:
        from xltn.artifacts import write_csv

        folder = ROOT / c['output_dir'] / task
        write_csv(folder / 'query_predictions.csv', [dict(r['prediction'], scope=r['meta']['scope']) for r in results])
        write_json(folder / 'query_details.json', dict(
            audio=inp['path'], gain=c['gain'], noise=c['add_noise'], retrained=False,
            results=[dict(method=r['method'], scope=r['meta']['scope'], scores=r['scores'].tolist(),
                          diagnostics=r['diagnostics']) for r in results]))
        print(f"Xuất thành công: {display_path(folder)}/query_predictions.csv · {len(results)} bản ghi")
        print(f"Xuất thành công: {display_path(folder)}/query_details.json")
    if c['show_figures'] or c['save_figures']:
        from .plots import required_figures, export
        import matplotlib.pyplot as plt

        figures = required_figures(inp, results, c)
        for name, fig in figures:
            export(fig, c, name)
        if c['show_figures']:
            plt.show()
        else:
            for _, fig in figures:
                plt.close(fig)
    return inp, results
