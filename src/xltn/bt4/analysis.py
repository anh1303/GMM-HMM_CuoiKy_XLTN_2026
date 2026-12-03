"""BT4 analysis helpers: D1 silence-trimming evidence and verified CV slide tables."""
import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from xltn.artifacts import read_csv, read_json, write_csv, write_json
from xltn.data import load_audio
from xltn.segmentation import segment
from . import cv, data, report

# Words with weak initial/final fricatives or stops (/s/, /t/, /p/, /c/)
SAMPLE_SPECS = [
    ("A", "VC024"),  # Xóa
    ("B", "VC043"),  # Sáu
    ("C", "VC012"),  # Tiếp
    ("D", "VC026"),  # Chạy
]


def _duration_stats(values):
    return dict(
        mean=round(float(np.mean(values)), 4),
        median=round(float(np.median(values)), 4),
        min=round(float(np.min(values)), 4),
        max=round(float(np.max(values)), 4),
    )


def _plot_crop_samples(out_dir, samples_by_key, sample_rate):
    fig, axes = plt.subplots(len(SAMPLE_SPECS), 2, figsize=(15, 3.1 * len(SAMPLE_SPECS)), layout="constrained")
    for (ax_raw, ax_crop), key in zip(axes, SAMPLE_SPECS):
        row, wave, seg = samples_by_key[key]
        raw_times = np.arange(len(wave)) / sample_rate
        start_s, end_s = seg.start / sample_rate, seg.end / sample_rate
        cropped = wave[seg.start:seg.end]
        crop_times = np.arange(len(cropped)) / sample_rate

        ax_raw.plot(raw_times, wave, lw=0.6, color="steelblue")
        ax_raw.axvspan(start_s, end_s, color="orange", alpha=0.18, label="D1 kept span")
        ax_raw.axvline(start_s, color="crimson", ls="--", lw=1.3, label=f"D1 start ({start_s:.3f}s)")
        ax_raw.axvline(end_s, color="darkgreen", ls="--", lw=1.3, label=f"D1 end ({end_s:.3f}s)")
        ax_raw.set(
            title=f"{row['file_id']} · '{row['label_raw']}' ({row['label_id']}) · raw {len(wave) / sample_rate:.2f}s",
            xlabel="Time (s)",
            ylabel="Amplitude",
        )
        ax_raw.legend(loc="upper right", fontsize=7.5)
        ax_raw.grid(alpha=0.25)

        trimmed_pct = 100.0 * (1.0 - len(cropped) / len(wave))
        ax_crop.plot(crop_times, cropped, lw=0.7, color="darkorange")
        ax_crop.set(
            title=f"After D1 ('words', 40ms pad) · kept {len(cropped) / sample_rate:.3f}s (trimmed {trimmed_pct:.1f}%)",
            xlabel="Cropped time (s)",
            ylabel="Amplitude",
        )
        ax_crop.grid(alpha=0.25)

    fig.suptitle("BT4 Silence Trimming Evidence: Detector D1 (words, 40 ms padding) on Weak-Consonant Words", fontsize=12)
    fig.savefig(out_dir / "d1_crop_evidence.png", dpi=140)
    plt.close(fig)


def run_crop_evidence(output):
    """Compute dataset-wide D1 trimming statistics and render weak-consonant waveform evidence."""
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    dsp = read_json(cv.DSP)
    sample_rate = dsp["audio"]["sample_rate"]
    labels = data.load_labels()
    rows = data.validate_train(data.build_rows(data.TRAIN_ROOT / "train", labels), labels)

    raw_durs, crop_durs, trim_ratios = [], [], []
    strictly_trimmed = 0
    fallbacks = Counter()
    samples_by_key = {}

    for row in rows:
        wave, _, _ = load_audio(row["path"], target_sr=sample_rate)
        seg, _, _ = segment(wave, dsp, "D1", "words")
        raw_s = len(wave) / sample_rate
        crop_s = (seg.end - seg.start) / sample_rate
        raw_durs.append(raw_s)
        crop_durs.append(crop_s)
        trim_ratios.append(1.0 - crop_s / raw_s)
        if seg.end - seg.start < len(wave):
            strictly_trimmed += 1
        fallbacks[seg.fallback or "NONE"] += 1

        key = (row["speaker_id"], row["label_id"])
        if key in SAMPLE_SPECS:
            samples_by_key[key] = (row, wave, seg)

    stats = dict(
        total_files=len(rows),
        strictly_trimmed_count=strictly_trimmed,
        strictly_trimmed_pct=round(100.0 * strictly_trimmed / len(rows), 2),
        raw_duration_s=_duration_stats(raw_durs),
        crop_duration_s=_duration_stats(crop_durs),
        trimmed_fraction_pct=dict(
            mean=round(100.0 * float(np.mean(trim_ratios)), 2),
            median=round(100.0 * float(np.median(trim_ratios)), 2),
        ),
        fallback_counts=dict(fallbacks),
    )
    write_json(out_dir / "d1_crop_stats.json", stats)
    _plot_crop_samples(out_dir, samples_by_key, sample_rate)
    print("D1 stats:", stats)
    return stats


def _format_grid_scope(selection):
    inputs = selection.get("inputs") or {}
    grid = inputs.get("grid")
    if not grid:
        return f"N_MFCC={cv.DIM}, {cv.N_FOLDS} speaker-disjoint folds"
    states = ",".join(str(val) for val in grid["states"])
    mixes = ",".join(str(val) for val in grid["mixtures"])
    folds = inputs.get("limit_folds", cv.N_FOLDS)
    return f"nStates in {{{states}}}, nMixes in {{{mixes}}}, N_MFCC={grid['dimension']}, {folds} speaker-disjoint folds"


def run_cv_analysis(cv_dir, output):
    """Export per-fold table, top directed confusions, winner confusion plot, and slide summary JSON."""
    cv_dir = Path(cv_dir)
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = data.load_labels()
    summary = read_csv(cv_dir / "summary.csv")
    selection = read_json(cv_dir / "selection.json")
    winner = selection["winner"]
    win_tag = f"S{winner['states']}_M{winner['mixtures']}"

    preds = read_csv(cv_dir / win_tag / "predictions.csv")
    metrics = read_json(cv_dir / win_tag / "metrics.json")

    fold_rows = []
    for fold in range(cv.N_FOLDS):
        fold_preds = [row for row in preds if int(row["fold_id"]) == fold]
        correct = sum(row["correct"] == "True" for row in fold_preds)
        total = len(fold_preds)
        speakers = ",".join(sorted({row["speaker_id"] for row in fold_preds}))
        fold_rows.append(
            dict(
                fold=fold,
                validation_speakers=speakers,
                correct=correct,
                total=total,
                accuracy_pct=round(100.0 * correct / total, 2),
            )
        )
    write_csv(out_dir / "cv_fold_table.csv", fold_rows)

    pair_files = {}
    pair_counts = Counter()
    for row in preds:
        if row["status"] == "PASS" and row["true_label_id"] != row["pred_label_id"]:
            key = (row["true_label_id"], row["pred_label_id"])
            pair_counts[key] += 1
            pair_files.setdefault(key, []).append(row["file_id"])

    conf_rows = [
        dict(
            true_label_id=true_id,
            true_word=labels[true_id],
            pred_label_id=pred_id,
            pred_word=labels[pred_id],
            count=count,
            file_ids=";".join(sorted(pair_files[(true_id, pred_id)])),
        )
        for (true_id, pred_id), count in pair_counts.most_common(20)
    ]
    write_csv(out_dir / "cv_top_confusions.csv", conf_rows)

    report.confusion(out_dir, metrics["confusion_counts"], labels, metrics["accuracy"], filename="cv_winner_confusion.png")

    recall_sorted = sorted(metrics["per_class_recall"].items(), key=lambda item: (item[1], item[0]))
    fold_accs = [row["accuracy_pct"] for row in fold_rows]
    analysis = dict(
        cv_dir=str(cv_dir),
        grid_scope=_format_grid_scope(selection),
        winner=winner,
        pooled_accuracy_pct=round(100.0 * metrics["accuracy"], 2),
        pooled_correct=sum(row["correct"] for row in fold_rows),
        pooled_total=sum(row["total"] for row in fold_rows),
        macro_f1_pct=round(100.0 * metrics["macro_f1"], 2),
        failure_count=metrics["failure_count"],
        fold_accuracy_mean_pct=round(float(np.mean(fold_accs)), 2),
        fold_accuracy_sample_sd_pct=round(float(np.std(fold_accs, ddof=1)), 2),
        fold_gap_pct=round(max(fold_accs) - min(fold_accs), 2),
        folds=fold_rows,
        top_confusions=conf_rows[:10],
        worst_words=[dict(label_id=k, word=labels[k], recall_pct=round(100.0 * v, 1)) for k, v in recall_sorted[:10]],
        best_words=[dict(label_id=k, word=labels[k], recall_pct=round(100.0 * v, 1)) for k, v in recall_sorted[-10:]],
        total_grid_configs=len(summary),
    )
    write_json(out_dir / "cv_analysis.json", analysis)
    print(f"Winner {win_tag}: {analysis['pooled_correct']}/{analysis['pooled_total']} ({analysis['pooled_accuracy_pct']}%)")
    return analysis


def _build_parser():
    parser = argparse.ArgumentParser(prog="python -m xltn.bt4.analysis", description="BT4 evidence & CV slide analysis")
    subparsers = parser.add_subparsers(dest="cmd", required=True)

    crop_parser = subparsers.add_parser("crop", help="export D1 silence-trimming stats and waveform figure")
    crop_parser.add_argument("--output", default="experiments/bt4/figures")

    cv_parser = subparsers.add_parser("cv", help="export verified per-fold table, confusions, and summary JSON")
    cv_parser.add_argument("--cv-dir", required=True)
    cv_parser.add_argument("--output", default="experiments/bt4/figures")
    return parser


def main():
    args = _build_parser().parse_args()
    if args.cmd == "crop":
        run_crop_evidence(args.output)
    else:
        run_cv_analysis(args.cv_dir, args.output)


if __name__ == "__main__":
    main()
