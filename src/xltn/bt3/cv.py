"""Five speaker-separated folds. A completed fold is published by atomic rename."""
import os
from contextlib import contextmanager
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


def dsp_config(center_c0=False, vtlp=False):
    dsp = read_json(DSP)
    if center_c0:
        dsp["mfcc"]["center_c0"] = True
    if vtlp:
        dsp["training_warps"] = [0.95, 1.05]
    return dsp


def provenance(center_c0=False, vtlp=False):
    core = Path(__file__).resolve().parents[1]
    sources = [*core.glob("*.py"), Path(__file__), core / "bt3/model.py"]
    return dict(train=sha256(TRAIN), folds=sha256(FOLDS), dsp=sha256(DSP),
                code={str(p.relative_to(core)): sha256(p) for p in sources},
                environment=environment(), **({"vtlp": True} if vtlp else {}), **({"center_c0": True} if center_c0 else {}))


def training_data(dsp):
    rows = read_manifest(TRAIN, Path.cwd())
    features = {r["file_id"]: sequence(r["relative_path"], dsp) for r in rows}
    for factor in dsp.get("training_warps", []):
        for row in rows:
            features[row["file_id"], factor] = sequence(row["relative_path"], dsp, warp_factor=factor)
    return rows, features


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


@contextmanager
def run_lock(out):
    """Hold an exclusive, nonblocking lock until the descriptor closes."""
    with (out / ".lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            # Windows permits byte-range locks beyond the end of a file.
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def run(config, output, *, center_c0=False, vtlp=False, jobs=1):
    out = task_path(output, "experiments")
    out.mkdir(parents=True, exist_ok=True)
    with run_lock(out):
        grid = read_json(config)
        expected = {"dimensions": [13, 26, 39], "states": [3, 4, 5], "mixtures": [1, 2, 3]}
        if grid != expected:
            raise ValueError("BT3 requires the fixed 27-setting grid")
        guard = dict(grid=grid, inputs=provenance(center_c0, vtlp))
        guard_path = out / "provenance.json"
        if guard_path.exists() and guard != read_json(guard_path):
            raise ValueError("Inputs or implementation changed. Use a fresh run path.")
        if not guard_path.exists():
            write_json(guard_path.with_suffix(".tmp"), guard)
            guard_path.with_suffix(".tmp").replace(guard_path)
        dsp = dsp_config(center_c0, vtlp)
        rows, features = training_data(dsp)
        folds = load_folds(FOLDS, rows)
        summaries = []
        for setting in itertools.product(grid["dimensions"], grid["states"], grid["mixtures"]):
            d, s, m = setting
            folder = out / f"D{d}_S{s}_M{m}"
            records, valid_folds, seconds = [], 0, 0.
            from joblib import Parallel, delayed
            Parallel(n_jobs=jobs)(delayed(checkpoint)(
                folder / f"fold{fold}", fold, *fold_records(rows, folds, fold), features, setting, dsp
            ) for fold in range(5))
            for fold in range(5):
                dest = folder / f"fold{fold}"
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
