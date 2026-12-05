"""Five speaker-separated folds. A completed fold is published by atomic rename."""
import fcntl
import itertools
import pickle
import tempfile
import time
from pathlib import Path

from xltn.artifacts import environment, read_csv, read_json, sha256, write_csv, write_json
from xltn.data import fold_records, load_folds, read_manifest
from xltn.evaluation import export_evaluation, prediction, ranking_key
from .model import LABELS, scores, sequence, train

TRAIN = Path("preflight/manifests/train_vowels.csv")
FOLDS = Path("preflight/manifests/proposed_vowel_folds.csv")
DSP = Path("configs/dsp_baseline.json")


def task_path(path, base):
    path = Path(path).resolve()
    if (Path(base) / "bt3").resolve() not in path.parents:
        raise ValueError(f"Choose an output under {base}/bt3/")
    return path


def dsp_config(center_c0=False):
    dsp = read_json(DSP)
    if center_c0:
        dsp["mfcc"]["center_c0"] = True
    return dsp


def provenance(center_c0=False):
    core = Path(__file__).resolve().parents[1]
    sources = [*core.glob("*.py"), Path(__file__), core / "bt3/model.py"]
    return dict(train=sha256(TRAIN), folds=sha256(FOLDS), dsp=sha256(DSP),
                code={str(p.relative_to(core)): sha256(p) for p in sources},
                environment=environment(), **({"center_c0": True} if center_c0 else {}))


def training_data(dsp):
    rows = read_manifest(TRAIN, Path.cwd())
    return rows, {r["file_id"]: sequence(r["relative_path"], dsp) for r in rows}


def checkpoint(folder, fold, train_rows, validation, features, setting, dsp):
    if folder.exists():
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "fold"
        stage.mkdir()
        start = time.monotonic()
        bundle, history = train(train_rows, features, setting, dsp)
        runtime = time.monotonic() - start
        records = []
        for row in validation:
            try:
                values = scores(bundle, features[row["file_id"]])
                record = prediction(row, values, LABELS, fold, folder.parent.name)
            except (ValueError, ArithmeticError) as exc:
                record = prediction(row, [], LABELS, fold, folder.parent.name, str(exc))
            records.append(record)
        metrics = export_evaluation(stage, records, LABELS)
        valid = metrics["failure_count"] == 0 and len(bundle["models"]) == len(LABELS)
        if valid:
            (stage / "model.pkl").write_bytes(pickle.dumps(bundle))
        write_csv(stage / "validation.csv", [dict(r, split="validation") for r in validation])
        write_json(stage / "history.json", history)
        write_json(stage / "status.json", dict(valid=valid, fit_seconds=runtime))
        stage.rename(folder)


def run(config, output, *, center_c0=False):
    out = task_path(output, "experiments")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid = read_json(config)
        expected = {"dimensions": [13, 26, 39], "states": [3, 4, 5], "mixtures": [1, 2, 3]}
        if grid != expected:
            raise ValueError("BT3 requires the fixed 27-setting grid")
        guard = dict(grid=grid, inputs=provenance(center_c0))
        guard_path = out / "provenance.json"
        if guard_path.exists() and guard != read_json(guard_path):
            raise ValueError("Inputs or implementation changed. Use a fresh run path.")
        if not guard_path.exists():
            write_json(guard_path.with_suffix(".tmp"), guard)
            guard_path.with_suffix(".tmp").replace(guard_path)
        dsp = dsp_config(center_c0)
        rows, features = training_data(dsp)
        folds = load_folds(FOLDS, rows)
        summaries = []
        for setting in itertools.product(grid["dimensions"], grid["states"], grid["mixtures"]):
            d, s, m = setting
            folder = out / f"D{d}_S{s}_M{m}"
            records, valid_folds, seconds = [], 0, 0.
            for fold in range(5):
                tr, va = fold_records(rows, folds, fold)
                dest = folder / f"fold{fold}"
                checkpoint(dest, fold, tr, va, features, setting, dsp)
                status = read_json(dest / "status.json")
                valid_folds += int(status["valid"])
                seconds += status["fit_seconds"]
                records.extend(read_csv(dest / "predictions.csv"))
            if {r["file_id"] for r in records} != set(folds):
                raise ValueError("Incomplete held-out predictions")
            metrics = export_evaluation(folder, records, LABELS)
            summary = dict(dimension=d, states=s, mixtures=m, valid_folds=valid_folds,
                           correct=sum(r["correct"] == "True" for r in records),
                           parameter_count=5 * (s * (m * 2*d + m-1) + s-1), runtime_s=seconds)
            for key in ("accuracy","macro_f1","failure_count","failure_rate","fold_accuracy_sample_sd"):
                summary[key] = metrics[key]
            summaries.append(summary)
            print(folder.name, summary["correct"], "/", len(rows), flush=True)
        write_csv(out / "summary.csv", summaries)
        eligible = [r for r in summaries if r["valid_folds"] == 5]
        winner = max(eligible, key=ranking_key) if eligible else None
        write_json(out / "selection.json", dict(winner=winner, inputs=guard["inputs"]))
        return summaries, winner
