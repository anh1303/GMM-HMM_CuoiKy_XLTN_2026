"""BT4 figures & reports: accuracy heatmap, EM history/curves, confusion matrix (+FAIL), Viterbi paths."""
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from xltn.artifacts import write_csv, write_json
from .model import LABELS, sequence, viterbi

EM_HISTORY_FIELDS = [
    "label_id",
    "label_raw",
    "attempt",
    "regularization_factor",
    "status",
    "stopping_reason",
    "occupancy_warning",
    "error",
    "em_updates",
    "total_log_likelihood",
    "log_likelihood_per_frame",
    "delta_ll_per_frame",
    "max_parameter_change",
    "min_mixture_effective_frames",
]

DEFAULT_SELECTED_EM_LABELS = ["VC001", "VC008", "VC024", "VC041", "VC049", "VC052"]

_EMPTY_ITER_FIELDS = dict(
    em_updates="",
    total_log_likelihood="",
    log_likelihood_per_frame="",
    delta_ll_per_frame="",
    max_parameter_change="",
    min_mixture_effective_frames="",
)


def grid_heatmap(out_dir, summaries):
    """Plot held-out speaker accuracy (%) across the (nStates, nMixes) grid."""
    states_list = sorted({row["states"] for row in summaries})
    mixes_list = sorted({row["mixtures"] for row in summaries})
    lookup = {(row["states"], row["mixtures"]): 100.0 * row["accuracy"] for row in summaries}
    acc = np.array([[lookup[(states, mixtures)] for mixtures in mixes_list] for states in states_list])

    fig, ax = plt.subplots(figsize=(5.4, 4.6), layout="constrained")
    image = ax.imshow(acc, cmap="Blues", alpha=0.7, aspect="auto")
    for (row_idx, col_idx), value in np.ndenumerate(acc):
        ax.text(col_idx, row_idx, f"{value:.1f}", ha="center", va="center")
    ax.set(
        xticks=range(len(mixes_list)),
        xticklabels=mixes_list,
        yticks=range(len(states_list)),
        yticklabels=states_list,
        xlabel="nMixes",
        ylabel="nStates",
    )
    fig.suptitle("5-fold speaker-held-out accuracy (%) · 39 MFCC")
    fig.colorbar(image, ax=ax)
    fig.savefig(Path(out_dir) / "accuracy_grid.png", dpi=130)
    plt.close(fig)


def _attempt_history_rows(label_id, label_raw, attempt_idx, attempt):
    base = dict(
        label_id=label_id,
        label_raw=label_raw,
        attempt=attempt_idx,
        regularization_factor=attempt.get("regularization_factor", 1),
        status=attempt.get("status", ""),
        stopping_reason=attempt.get("stopping_reason", ""),
        occupancy_warning=attempt.get("occupancy_warning", ""),
        error=attempt.get("error", ""),
    )
    steps = attempt.get("history") or []
    if not steps:
        return [dict(base, **_EMPTY_ITER_FIELDS)]
    return [
        dict(
            base,
            em_updates=step["em_updates"],
            total_log_likelihood=step["total_log_likelihood"],
            log_likelihood_per_frame=step["log_likelihood_per_frame"],
            delta_ll_per_frame="" if step.get("delta_ll_per_frame") is None else step["delta_ll_per_frame"],
            max_parameter_change="" if step.get("max_parameter_change") is None else step["max_parameter_change"],
            min_mixture_effective_frames=step.get("min_mixture_effective_frames", ""),
        )
        for step in steps
    ]


def export_em_history(out_dir, history, word_names):
    """Export per-iteration EM log-likelihoods across all attempts (including retries) to CSV & JSON."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for label_id in LABELS:
        label_raw = word_names.get(label_id, label_id)
        for attempt_idx, attempt in enumerate(history.get(label_id, [])):
            rows.extend(_attempt_history_rows(label_id, label_raw, attempt_idx, attempt))

    csv_path = out_dir / "em_history.csv"
    write_csv(csv_path, rows, EM_HISTORY_FIELDS)
    write_json(out_dir / "em_history.json", history)
    return csv_path


def _load_final_curves(history, history_csv=None):
    """Return {label_id: (updates, total_ll, ll_per_frame, stopping, n_attempts)} from CSV if present."""
    if history_csv is not None and Path(history_csv).is_file():
        grouped = {}
        with Path(history_csv).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                grouped.setdefault(row["label_id"], {}).setdefault(int(row["attempt"]), []).append(row)
        curves = {}
        for label_id in LABELS:
            attempts = grouped.get(label_id, {})
            final_attempt = max(attempts)
            steps = [row for row in attempts[final_attempt] if row["em_updates"] != ""]
            curves[label_id] = (
                [int(row["em_updates"]) for row in steps],
                [float(row["total_log_likelihood"]) for row in steps],
                [float(row["log_likelihood_per_frame"]) for row in steps],
                steps[-1]["stopping_reason"] if steps else "",
                len(attempts),
            )
        return curves

    curves = {}
    for label_id in LABELS:
        attempts = history[label_id]
        final = attempts[-1]
        steps = final["history"]
        curves[label_id] = (
            [step["em_updates"] for step in steps],
            [step["total_log_likelihood"] for step in steps],
            [step["log_likelihood_per_frame"] for step in steps],
            final.get("stopping_reason", ""),
            len(attempts),
        )
    return curves


def _resolve_em_csv(out_dir, history_csv):
    candidate = Path(history_csv) if history_csv is not None else Path(out_dir) / "em_history.csv"
    return candidate if candidate.is_file() else None


def _infer_settings_label(history, settings):
    if settings is not None:
        states, mixtures = settings
        return f"BT4 · {states} states, {mixtures} mixtures"
    for label_id in LABELS:
        attempts = history.get(label_id) or []
        if attempts and "states" in attempts[-1] and "mixtures" in attempts[-1]:
            return f"BT4 · {attempts[-1]['states']} states, {attempts[-1]['mixtures']} mixtures"
    return "BT4"


def em_curves(out_dir, history, word_names, history_csv=None):
    """Plot total log-likelihood vs EM iteration for all 52 words (uses em_history.csv if present)."""
    out_dir = Path(out_dir)
    curves = _load_final_curves(history, _resolve_em_csv(out_dir, history_csv))
    fig, axes = plt.subplots(13, 4, figsize=(16, 30), layout="constrained")
    for ax, label_id in zip(axes.ravel(), LABELS):
        updates, total_ll, _, _, num_attempts = curves[label_id]
        ax.plot(updates, total_ll)
        retry_tag = f" [retry×{num_attempts - 1}]" if num_attempts > 1 else ""
        ax.set_title(f"{word_names[label_id]} ({label_id}){retry_tag}", fontsize=8)
        ax.tick_params(labelsize=6)
    fig.supxlabel("EM iteration")
    fig.supylabel("Total log-likelihood")
    fig.savefig(out_dir / "em_convergence.png", dpi=110)
    plt.close(fig)


def em_selected_curves(out_dir, history, word_names, selected_labels=None, history_csv=None, settings=None):
    """Plot 6 large, slide-ready EM convergence curves (Total LL and LL/frame)."""
    out_dir = Path(out_dir)
    curves = _load_final_curves(history, _resolve_em_csv(out_dir, history_csv))
    if selected_labels is None:
        selected_labels = list(DEFAULT_SELECTED_EM_LABELS)
        retried = [label_id for label_id in LABELS if curves[label_id][4] > 1]
        if retried and retried[0] not in selected_labels:
            selected_labels[-1] = retried[0]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), layout="constrained")
    for ax, label_id in zip(axes.ravel(), selected_labels):
        updates, total_ll, ll_per_frame, stopping, num_attempts = curves[label_id]
        line_total = ax.plot(updates, total_ll, color="tab:blue", marker="o", ms=3, lw=1.8, label="Total LL")
        ax.set_xlabel("EM iteration", fontsize=9)
        ax.set_ylabel("Total log-likelihood", color="tab:blue", fontsize=9)
        ax.tick_params(axis="y", labelcolor="tab:blue", labelsize=8)
        ax.grid(alpha=0.25)

        ax_frame = ax.twinx()
        line_frame = ax_frame.plot(updates, ll_per_frame, color="tab:orange", ls="--", lw=1.4, label="LL / frame")
        ax_frame.set_ylabel("LL / frame", color="tab:orange", fontsize=9)
        ax_frame.tick_params(axis="y", labelcolor="tab:orange", labelsize=8)

        retry_tag = f" · retry×{num_attempts - 1}" if num_attempts > 1 else ""
        num_iters = max(len(updates) - 1, 0)
        ax.set_title(f"{word_names[label_id]} ({label_id}) · {num_iters} iters · {stopping}{retry_tag}", fontsize=9.5)
        lines = line_total + line_frame
        ax.legend(lines, [line.get_label() for line in lines], loc="lower right", fontsize=8)

    fig.suptitle(f"Selected EM Log-Likelihood Convergence Curves ({_infer_settings_label(history, settings)})", fontsize=12)
    fig.savefig(out_dir / "em_selected.png", dpi=140)
    plt.close(fig)


def confusion(out_dir, matrix, word_names, accuracy, filename="confusion.png"):
    """Plot confusion matrix including the FAIL column when present."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = np.asarray(matrix, dtype=int)
    num_classes = len(LABELS)
    has_fail = counts.shape[1] == num_classes + 1
    num_cols = num_classes + 1 if has_fail else num_classes
    counts = counts[:, :num_cols]

    fig, ax = plt.subplots(figsize=(17, 14), layout="constrained")
    ax.imshow(counts, cmap="Blues", vmin=0, alpha=0.6)
    for (row_idx, col_idx), value in np.ndenumerate(counts):
        if value:
            ax.text(col_idx, row_idx, str(value), ha="center", va="center", fontsize=6)

    word_block = counts[:, :num_classes]
    diagonal = word_block.diagonal()
    off_diag = word_block.copy()
    np.fill_diagonal(off_diag, 0)

    for idx in np.flatnonzero((diagonal == diagonal.max()) & (diagonal > 0)):
        ax.add_patch(Rectangle((idx - 0.48, idx - 0.48), 0.96, 0.96, fill=False, edgecolor="green", lw=2))
    if off_diag.max() > 0:
        for row_idx, col_idx in zip(*np.nonzero(off_diag == off_diag.max())):
            ax.add_patch(Rectangle((col_idx - 0.48, row_idx - 0.48), 0.96, 0.96, fill=False, edgecolor="red", lw=2))
    if has_fail:
        ax.axvline(num_classes - 0.5, color="black", ls="--", lw=1.0, alpha=0.6)
        for row_idx in np.flatnonzero(counts[:, num_classes] > 0):
            ax.add_patch(Rectangle((num_classes - 0.48, row_idx - 0.48), 0.96, 0.96, fill=False, edgecolor="darkorange", lw=1.8))

    names = [word_names[label_id] for label_id in LABELS]
    xlabels = names + (["FAIL"] if has_fail else [])
    fail_total = int(counts[:, num_classes].sum()) if has_fail else 0
    acc_text = "No known labels" if accuracy is None else f"{100.0 * accuracy:.2f}% correct"
    ax.set(
        xticks=range(num_cols),
        yticks=range(num_classes),
        xlabel="Predicted word",
        ylabel="True word",
        title=f"BT4 confusion matrix · {acc_text} · FAIL={fail_total} (green: most correct, red: most confused)",
    )
    ax.set_xticklabels(xlabels, rotation=90, fontsize=6)
    ax.set_yticklabels(names, fontsize=6)
    fig.savefig(out_dir / filename, dpi=120)
    plt.close(fig)


def _select_viterbi_rows(valid_rows, max_samples, seed):
    rng = random.Random(seed)
    labeled = [row for row in valid_rows if row.get("label_id")]
    unlabeled = [row for row in valid_rows if not row.get("label_id")]
    if len(labeled) >= max_samples:
        return rng.sample(labeled, max_samples)
    remaining = min(max_samples - len(labeled), len(unlabeled))
    return list(labeled) + rng.sample(unlabeled, remaining)


def viterbi_paths(out_dir, bundle, rows, predictions, word_names, k=5, seed=0, features=None):
    """Plot the Viterbi state path of the predicted HMM for up to k valid (PASS) utterances."""
    dsp = bundle["dsp"]
    pred_by_id = {record["file_id"]: record for record in predictions}
    valid_rows = [
        row
        for row in rows
        if pred_by_id.get(row["file_id"], {}).get("status") == "PASS"
        and pred_by_id[row["file_id"]].get("pred_label_id") in bundle["models"]
    ]
    if not valid_rows:
        return []

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    picked_rows = _select_viterbi_rows(valid_rows, k, seed)

    fig, axes = plt.subplots(len(picked_rows), 2, figsize=(14, 3.2 * len(picked_rows)), layout="constrained")
    filenames = ", ".join(row.get("relative_path", Path(row["path"]).name) for row in picked_rows)
    fig.suptitle(f"Viterbi · {len(picked_rows)} mẫu chọn ngẫu nhiên, seed = {seed}\n{filenames}", wrap=True)
    axes = np.atleast_2d(axes)
    hop_s = dsp["framing"]["hop_ms"] / 1000.0

    for (ax_mfcc, ax_path), row in zip(axes, picked_rows):
        record = pred_by_id[row["file_id"]]
        feats = (
            features[row["file_id"]]
            if (features is not None and row["file_id"] in features)
            else sequence(row["path"], dsp)
        )
        pred_label = record["pred_label_id"]
        log_prob, state_path = viterbi(bundle, feats, pred_label)
        times = np.arange(len(feats)) * hop_s
        t_end = max(float(times[-1]), hop_s)

        ax_mfcc.imshow(feats[:, :13].T, origin="lower", aspect="auto", extent=[0, t_end, 0, 13], cmap="magma")
        is_ok = record["correct"] is True or str(record["correct"]) == "True"
        true_word = word_names.get(row.get("label_id", ""), "UNKNOWN")
        verdict = "UNKNOWN" if not row.get("label_id") else ("OK" if is_ok else "WRONG")
        ax_mfcc.set(
            title=f"{row['file_id']}  true={true_word}  pred={word_names[pred_label]}  {verdict}",
            ylabel="MFCC 0-12",
            xlabel="s",
        )

        num_states = bundle["models"][pred_label].n_components
        ax_path.step(times, state_path, where="post")
        ax_path.set(
            ylim=(-0.5, num_states - 0.5),
            yticks=range(num_states),
            ylabel="HMM state",
            xlabel="s",
            title=f"Viterbi path · log P = {log_prob:.1f}",
        )
        ax_path.grid(alpha=0.3)

    fig.savefig(out_dir / "viterbi_paths.png", dpi=120)
    plt.close(fig)
    return [row["file_id"] for row in picked_rows]
