"""Compare C0 centering with the saved BT3 winner on identical held-out recordings."""
import argparse
from pathlib import Path

from xltn.artifacts import read_csv, read_json, write_csv, write_json
from xltn.bt3 import cv
from xltn.bt3.model import LABELS
from xltn.data import fold_records, load_folds
from xltn.evaluation import export_evaluation


def compare(baseline, output):
    selection = read_json(baseline / "selection.json")
    inputs = cv.provenance(center_c0=True)
    old = selection["inputs"]
    if old.get("center_c0") or any(old[k] != inputs[k] for k in ("train", "folds", "dsp")):
        raise ValueError("Expected an uncentered baseline with matching training data, folds and DSP")
    winner = selection["winner"]
    setting = tuple(winner[k] for k in ("dimension", "states", "mixtures"))
    key = "D{}_S{}_M{}".format(*setting)
    reference = read_csv(baseline / key / "predictions.csv")
    by_id = {r["file_id"]: r for r in reference}
    dsp = cv.dsp_config(center_c0=True)
    rows, features = cv.training_data(dsp)
    folds = load_folds(cv.FOLDS, rows)
    if len(reference) != len(rows) or set(by_id) != set(folds):
        raise ValueError("Baseline predictions must cover each training ID exactly once")
    output = cv.task_path(output, "experiments")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "provenance.json", dict(inputs=inputs, baseline=str(baseline), setting=setting))
    predictions, paired = [], []
    for fold in range(5):
        train, validation = fold_records(rows, folds, fold)
        folder = output / key / f"fold{fold}"
        cv.checkpoint(folder, fold, train, validation, features, setting, dsp)
        for row in read_csv(folder / "predictions.csv"):
            previous = by_id[row["file_id"]]
            if any(previous[k] != row[k] for k in ("fold_id", "speaker_id", "true_label_id")):
                raise ValueError(f"Unmatched baseline row for {row['file_id']}")
            predictions.append(row)
            paired.append(dict(file_id=row["file_id"], speaker=row["speaker_id"], fold=fold,
                               truth=row["true_label_id"], baseline=previous["pred_label_id"],
                               centered=row["pred_label_id"], baseline_status=previous["status"],
                               centered_status=row["status"]))
    metrics = export_evaluation(output / key, predictions, LABELS)
    write_csv(output / "paired.csv", paired)
    gained = sum(r["baseline"] != r["truth"] == r["centered"] for r in paired)
    lost = sum(r["baseline"] == r["truth"] != r["centered"] for r in paired)
    print(f"{key}: {metrics['accuracy']:.2%}, {gained} gained, {lost} lost, "
          f"{metrics['failure_count']} technical failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-cv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    compare(args.baseline_cv, args.output)
