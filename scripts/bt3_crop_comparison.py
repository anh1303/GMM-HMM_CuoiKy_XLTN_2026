"""Paired, training-only CV: keep full-context deltas and vary frame selection."""
import argparse
from itertools import product
from pathlib import Path

from xltn.artifacts import read_csv, read_json, write_csv, write_json
from xltn.bt3.cv import DSP, TRAIN, FOLDS, checkpoint, provenance
from xltn.data import fold_records, load_audio, load_folds, read_manifest
from xltn.features import extract
from xltn.segmentation import segment, region_selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-cv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    guard = read_json(args.full_cv / "provenance.json")
    if guard["inputs"] != provenance():
        raise ValueError("Full-crop run must use matching code, folds, data and DSP")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "provenance.json", dict(full_cv=str(args.full_cv), **guard))
    rows = read_manifest(TRAIN, Path.cwd())
    folds = load_folds(FOLDS, rows)
    dsp = read_json(DSP)
    features = {}
    for row in rows:
        x, _, _ = load_audio(row["relative_path"])
        crop, _, _ = segment(x, dsp, "D0", "vowels")
        frames, _ = extract(x[crop.start:crop.end], dsp)
        indices = region_selection(x, crop, dsp, "middle")["indices"]
        features[row["file_id"]] = frames[indices]
    summary = []
    grid = guard["grid"]
    for setting in product(grid["dimensions"], grid["states"], grid["mixtures"]):
        key = "D{}_S{}_M{}".format(*setting)
        base = {r["file_id"]:r for r in read_csv(args.full_cv/key/"predictions.csv")}
        paired = []
        valid = 0
        for fold in range(5):
            tr, va = fold_records(rows, folds, fold)
            dest = args.output/key/f"fold{fold}"
            checkpoint(dest, fold, tr, va, features, setting, dsp)
            # The production predictor uses the full crop. Publish only evaluation
            # artifacts for this ablation so its bundles cannot be used with that frontend.
            (dest/"model.pkl").unlink(missing_ok=True)
            valid += read_json(dest/"status.json")["valid"]
            for r in read_csv(dest/"predictions.csv"):
                old = base[r["file_id"]]
                assert int(old["fold_id"]) == fold
                paired.append(dict(file_id=r["file_id"], fold=fold, truth=r["true_label_id"],
                                   full=old["pred_label_id"], middle=r["pred_label_id"], status=r["status"]))
        assert len(paired)==len({r["file_id"] for r in paired})==len(rows)
        write_csv(args.output/key/"paired.csv", paired)
        full = sum(r["full"]==r["truth"] for r in paired)
        middle = sum(r["middle"]==r["truth"] for r in paired)
        summary.append(dict(setting=key, full_correct=full, middle_correct=middle,
                            delta=middle-full, valid_middle_folds=valid,
                            failures=sum(r["status"]!="PASS" for r in paired)))
        write_csv(args.output/"summary.csv", summary)


if __name__ == "__main__":
    main()
