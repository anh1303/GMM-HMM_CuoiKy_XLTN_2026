"""Compare endpoints on the same saved models and five held-out speaker folds."""
import pickle
from itertools import product
from pathlib import Path

import numpy as np

from xltn.artifacts import read_csv, read_json, sha256, write_csv, write_json
from xltn.data import fold_records, load_folds
from xltn.evaluation import export_evaluation, prediction, ranking_key
from . import cv, decoding
from .model import LABELS, scores


def decoder_signature():
    return sha256(decoding.__file__)


def run(source, output):
    source = Path(source)
    guard = read_json(source / "provenance.json")
    original = guard["inputs"]
    center_c0 = original.get("center_c0", False)
    inputs = cv.provenance(center_c0, original.get("vtlp", False))
    if original != inputs:
        raise ValueError("Source CV must match training inputs and feature implementation")
    grid = guard["grid"]
    if grid != read_json("configs/bt3/grid.json"):
        raise ValueError("Expected the complete BT3 model-selection grid")
    dsp = cv.dsp_config(center_c0, original.get("vtlp", False))
    rows, features = cv.training_data(dsp)
    folds = load_folds(cv.FOLDS, rows)
    out = cv.task_path(output, "experiments")
    out.mkdir(parents=True, exist_ok=False)
    summaries = []
    source_summary = {(int(r["dimension"]), int(r["states"]), int(r["mixtures"])): r
                      for r in read_csv(source / "summary.csv")}
    for setting in product(grid["dimensions"], grid["states"], grid["mixtures"]):
        key = "D{}_S{}_M{}".format(*setting)
        records, pairs = [], []
        valid = 0
        for fold in range(5):
            folder = source / key / f"fold{fold}"
            train, held_out = fold_records(rows, folds, fold)
            old = {r["file_id"]: r for r in read_csv(folder / "predictions.csv")}
            if set(old) != {r["file_id"] for r in held_out}:
                raise ValueError(f"Validation IDs differ in {folder}")
            bundle = None
            if read_json(folder / "status.json")["valid"]:
                bundle = pickle.loads((folder / "model.pkl").read_bytes())
                if (set(bundle["training_ids"]) != {r["file_id"] for r in train}
                        or tuple(bundle["settings"]) != setting or bundle["dsp"] != dsp):
                    raise ValueError(f"Training IDs, setting or features differ in {folder}")
            fold_predictions = []
            for row in held_out:
                fid = row["file_id"]
                before = old[fid]
                if (before["true_label_id"] != row["label_id"] or before["speaker_id"] != row["speaker_id"]
                        or int(before["fold_id"]) != fold):
                    raise ValueError(f"Prediction metadata differs for {folder}/{fid}")
                if bundle is None:
                    after = prediction(row, [], LABELS, fold, key, "Source fold has no valid model")
                else:
                    x = features[fid]
                    any_scores = scores(bundle, x)
                    if (LABELS[np.argmax(any_scores)] != before["pred_label_id"]
                            or not np.isclose(max(any_scores), float(before["score_top1"]), rtol=0, atol=1e-8)):
                        raise ValueError(f"Could not reproduce baseline for {folder}/{fid}")
                    after = prediction(row, decoding.final_scores(bundle, x), LABELS, fold, key)
                fold_predictions.append(after)
                pairs.append(dict(file_id=fid, speaker=row["speaker_id"], fold=fold, truth=row["label_id"],
                                  any_state=before["pred_label_id"], final_state=after["pred_label_id"],
                                  any_status=before["status"], final_status=after["status"]))
            valid += int(all(r["status"] == "PASS" for r in fold_predictions))
            records.extend(fold_predictions)
        dest = out / key
        metrics = export_evaluation(dest, records, LABELS)
        write_csv(dest / "paired.csv", pairs)
        write_json(dest / "decoding.json", {"final_state": True})
        original_row = source_summary[setting]
        gained = sum(r["any_state"] != r["truth"] == r["final_state"] for r in pairs)
        lost = sum(r["any_state"] == r["truth"] != r["final_state"] for r in pairs)
        summaries.append(dict(dimension=setting[0], states=setting[1], mixtures=setting[2],
                              valid_folds=valid, correct=sum(r["correct"] for r in records),
                              baseline_correct=int(original_row["correct"]), gained=gained, lost=lost,
                              parameter_count=int(original_row["parameter_count"]),
                              runtime_s=float(original_row["runtime_s"]),
                              **{k: metrics[k] for k in ("accuracy", "macro_f1", "failure_count",
                                                         "failure_rate", "fold_accuracy_sample_sd")}))
    winner = max((s for s in summaries if s["valid_folds"] == 5), key=ranking_key, default=None)
    write_csv(out / "summary.csv", summaries)
    write_json(out / "selection.json", dict(winner=winner, inputs=inputs, final_state=True,
                                          decoder_sha256=decoder_signature(), source_cv=str(source)))
    return summaries, winner
