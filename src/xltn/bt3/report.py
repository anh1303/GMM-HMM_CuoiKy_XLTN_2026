"""BT3 exam figures. Numerical CSV/JSON files are kept alongside each figure."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from xltn.artifacts import read_csv, read_json, write_json
from xltn.evaluation import export_evaluation
from .cv import task_path
from .model import LABELS


def grid_figures(output, summaries):
    eligible = [100 * row["accuracy"] for row in summaries if row["valid_folds"] == 5]
    lower = np.floor(min(eligible)) if eligible else 0
    upper = max(lower + 1, np.ceil(max(eligible))) if eligible else 100
    palette = plt.get_cmap("viridis")
    norm = plt.Normalize(lower, upper)
    for dimension in (13, 26, 39):
        values = np.full((3, 3), np.nan)
        fig, ax = plt.subplots()
        for row in summaries:
            if row["dimension"] != dimension:
                continue
            i, j = row["states"] - 3, row["mixtures"] - 1
            label = "FAIL"
            if row["valid_folds"] == 5:
                values[i, j] = 100 * row["accuracy"]
                label = f"{values[i, j]:.1f}"
            rgb = np.array(palette(norm(values[i, j]))[:3])
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
            dark = np.isfinite(values[i, j]) and linear @ [.2126, .7152, .0722] < .179
            ax.text(j, i, label, ha="center", va="center", color="white" if dark else "black")
        image = ax.imshow(values, cmap=palette, norm=norm)
        ax.set(xticks=range(3), xticklabels=[1, 2, 3], yticks=range(3), yticklabels=[3, 4, 5],
               xlabel="Gaussian components per state", ylabel="Hidden states",
               title=f"Held-out speaker accuracy · {dimension} MFCC features")
        fig.colorbar(image, ax=ax, label="Correct recordings (%)")
        fig.savefig(Path(output) / f"accuracy_D{dimension}.png", bbox_inches="tight")
        plt.close(fig)


def training_curves(output, histories, *, setting=None):
    for label, attempts in histories.items():
        last = attempts[-1]
        history = last["history"]
        updates = [row["em_updates"] for row in history]
        fig, axes = plt.subplots(2, 1, sharex=True, layout="constrained")
        for ax, field, ylabel in zip(axes, ["total_log_likelihood", "log_likelihood_per_frame"],
                                     ["Total log-likelihood", "Log-likelihood / frame"]):
            ax.plot(updates, [r[field] for r in history])
            ax.set_ylabel(ylabel)
        axes[-1].set_xlabel("EM updates")
        if setting:
            fig.suptitle("Log-likelihood qua các vòng EM của GMM-HMM có hiệp phương sai đường chéo\n"
                         f"— nguyên âm /{label}/ ({setting})", fontsize=11)
        else:
            fig.suptitle(f"Training /{label}/ · {last['stopping_reason']}")
        fig.savefig(output / f"training_{label}.png")
        plt.close(fig)


def evaluate(predictions, output):
    rows = read_csv(predictions)
    if not rows:
        raise ValueError("Empty predictions")
    dest = task_path(output, "experiments")
    dest.mkdir(parents=True, exist_ok=False)
    result = export_evaluation(dest, rows, LABELS)
    decoding = Path(predictions).with_name("decoding.json")
    if decoding.is_file():
        write_json(dest / "decoding.json", read_json(decoding))
    counts = np.array(result["confusion_counts"])
    fig, ax = plt.subplots(layout="constrained")
    ax.imshow(counts, cmap="Blues", vmin=0, alpha=0.6)
    for (i, j), value in np.ndenumerate(counts):
        ax.text(j, i, str(value), ha="center", va="center")
    diagonal = counts.diagonal()
    errors = counts[:, :len(LABELS)].copy()
    np.fill_diagonal(errors, 0)
    for mask, color in [(np.diag(diagonal == diagonal.max()) & (np.diag(diagonal) > 0), "green"),
                        ((errors == errors.max()) & (errors > 0), "red")]:
        for i, j in zip(*mask.nonzero()):
            ax.add_patch(Rectangle((j-.48, i-.48), .96, .96, fill=False, edgecolor=color, lw=2))
    accuracy = result["accuracy"]
    title = "No known labels" if accuracy is None else f"Vowel recognition · {accuracy:.1%} correct"
    ax.set(xticks=range(6), xticklabels=result["confusion_columns"], yticks=range(5),
           yticklabels=LABELS, xlabel="Predicted vowel", ylabel="True vowel", title=title)
    fig.savefig(dest / "confusion.png")
    plt.close(fig)
    print(title, flush=True)
