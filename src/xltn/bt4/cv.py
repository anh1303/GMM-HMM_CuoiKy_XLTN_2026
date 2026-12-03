"""BT4 model selection: 5 speaker-held-out folds x (nStates x nMixes), N_MFCC fixed at 39."""
import itertools
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from xltn.artifacts import environment, read_json, sha256, write_csv, write_json
from xltn.evaluation import export_evaluation, prediction, ranking_key
from . import data
from .model import DIM, LABELS, extract_all, scores, train

DSP = Path("configs/dsp_baseline.json")
GRID = Path("configs/bt4/grid.json")
N_FOLDS = 5


def _is_positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def validate_grid(grid):
    """Validate BT4 CV grid schema and enforce fixed dimension=39."""
    if not isinstance(grid, dict):
        raise ValueError("Grid config must be a JSON object")
    required = {"dimension", "states", "mixtures"}
    missing = sorted(required - set(grid))
    extra = sorted(set(grid) - required)
    if missing or extra:
        raise ValueError(f"Invalid grid keys: missing={missing}, unexpected={extra}")

    dimension = grid["dimension"]
    if not _is_positive_int(dimension) or dimension != DIM:
        raise ValueError(f"BT4 grid requires fixed dimension={DIM}, got {dimension!r}")

    for key in ("states", "mixtures"):
        values = grid[key]
        if (
            not isinstance(values, list)
            or not values
            or not all(_is_positive_int(val) for val in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError(f"Grid '{key}' must be a non-empty list of distinct positive integers, got {values!r}")
    return grid


def training_provenance(rows, dsp_path=DSP):
    """Deterministic fingerprint of training inputs, DSP config, folds, code, and environment."""
    core_dir = Path(__file__).resolve().parents[1]
    bt4_dir = Path(__file__).resolve().parent
    code_files = [
        bt4_dir / "data.py",
        bt4_dir / "model.py",
        bt4_dir / "cv.py",
        core_dir / "acoustic.py",
        core_dir / "data.py",
        core_dir / "dsp.py",
        core_dir / "evaluation.py",
        core_dir / "features.py",
        core_dir / "segmentation.py",
    ]
    return dict(
        dsp=read_json(dsp_path),
        dsp_sha256=sha256(dsp_path),
        folds=data.FOLD_SPEAKERS,
        text_labels_sha256=sha256(data.TRAIN_ROOT / "TextLabels.docx"),
        wav_sha256={row["file_id"]: sha256(row["path"]) for row in sorted(rows, key=lambda item: item["file_id"])},
        code_sha256={str(path.relative_to(core_dir)).replace("\\", "/"): sha256(path) for path in code_files},
        environment=environment(),
    )


def provenance(rows, grid_path, dsp_path, limit_folds):
    """Full CV provenance: validated grid, fold count, and training fingerprint."""
    grid = validate_grid(read_json(grid_path))
    return dict(grid=grid, limit_folds=int(limit_folds), **training_provenance(rows, dsp_path))


def _fold_job(args):
    """Train all 52 word models on one fold's training speakers and score held-out speakers."""
    states, mixtures, fold, train_rows, val_rows, features, dsp = args
    run_id = f"S{states}_M{mixtures}"
    start_time = time.perf_counter()
    bundle, _ = train(train_rows, features, (states, mixtures), dsp, keep_history=False)

    records = []
    for row in val_rows:
        try:
            values = scores(bundle, features[row["file_id"]])
            records.append(prediction(row, values, LABELS, fold, run_id))
        except (ValueError, ArithmeticError) as exc:
            records.append(prediction(row, [], LABELS, fold, run_id, str(exc)))

    failed_labels = [label for label in LABELS if label not in bundle["models"]]
    runtime_s = time.perf_counter() - start_time
    return states, mixtures, fold, records, failed_labels, runtime_s


def _save_fold(out_dir, states, mixtures, fold, records, failed_labels, runtime_s):
    setting_dir = out_dir / f"S{states}_M{mixtures}"
    setting_dir.mkdir(exist_ok=True)
    target = setting_dir / f"fold{fold}.pkl"
    tmp_path = setting_dir / f"fold{fold}.tmp.pkl"
    tmp_path.write_bytes(pickle.dumps(dict(records=records, failed=failed_labels, runtime_s=runtime_s)))
    tmp_path.replace(target)
    acc = sum(record["correct"] is True for record in records) / len(records)
    print(f"S{states} M{mixtures} fold{fold}: {acc:.1%} failed_models={len(failed_labels)} ({runtime_s:.1f}s)", flush=True)


def _load_fold_checkpoint(path):
    payload = pickle.loads(Path(path).read_bytes())
    if isinstance(payload, dict):
        return payload["records"], payload["failed"], float(payload["runtime_s"])
    records, failed_labels = payload
    return records, failed_labels, 0.0


def _verify_or_write_provenance(out_dir, prov):
    prov_path = out_dir / "provenance.json"
    existing_ckpts = list(out_dir.glob("S*_M*/fold*.pkl"))
    if prov_path.exists():
        if read_json(prov_path) != prov:
            raise ValueError("CV provenance mismatch (inputs, config, or code changed). Use a fresh output directory.")
    elif existing_ckpts:
        raise ValueError("Found existing fold checkpoints without provenance.json. Use a fresh output directory.")
    else:
        tmp_path = prov_path.with_suffix(".tmp")
        write_json(tmp_path, prov)
        tmp_path.replace(prov_path)


def _pending_tasks(out_dir, grid, rows, features, dsp, limit_folds):
    tasks = []
    for states, mixtures in itertools.product(grid["states"], grid["mixtures"]):
        for fold in range(limit_folds):
            if (out_dir / f"S{states}_M{mixtures}" / f"fold{fold}.pkl").exists():
                continue
            train_rows, val_rows = data.split_fold(rows, fold)
            tasks.append((states, mixtures, fold, train_rows, val_rows, features, dsp))
    return tasks


def _execute_tasks(out_dir, tasks, workers):
    print(f"{len(tasks)} fold-jobs on {workers} workers", flush=True)
    if not tasks:
        return
    if workers == 1:
        for result in map(_fold_job, tasks):
            _save_fold(out_dir, *result)
    else:
        with ProcessPoolExecutor(workers) as executor:
            for result in executor.map(_fold_job, tasks):
                _save_fold(out_dir, *result)


def _summarize_setting(out_dir, dimension, states, mixtures, limit_folds):
    setting_dir = out_dir / f"S{states}_M{mixtures}"
    records, invalid_folds, total_runtime = [], 0, 0.0
    for fold in range(limit_folds):
        fold_records, failed_labels, runtime_s = _load_fold_checkpoint(setting_dir / f"fold{fold}.pkl")
        records.extend(fold_records)
        invalid_folds += int(bool(failed_labels))
        total_runtime += runtime_s

    metrics = export_evaluation(setting_dir, records, LABELS)
    param_count = len(LABELS) * (states * (mixtures * 2 * dimension + mixtures - 1) + states - 1)
    return dict(
        dimension=dimension,
        states=states,
        mixtures=mixtures,
        valid_folds=limit_folds - invalid_folds,
        accuracy=metrics["accuracy"],
        accuracy_pct=round(100.0 * metrics["accuracy"], 2),
        macro_f1=metrics["macro_f1"],
        failure_count=metrics["failure_count"],
        failure_rate=metrics["failure_rate"],
        fold_accuracy_sample_sd=metrics["fold_accuracy_sample_sd"],
        parameter_count=param_count,
        runtime_s=round(total_runtime, 3),
    )


def run(output, grid_path=GRID, wav_root=data.TRAIN_ROOT / "train", workers=None, limit_folds=N_FOLDS):
    """Run (or safely resume) speaker-independent CV across the configured (states, mixtures) grid."""
    grid = validate_grid(read_json(grid_path))
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    dsp = read_json(DSP)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)

    labels = data.load_labels()
    rows = data.validate_train(data.build_rows(wav_root, labels), labels)
    prov = dict(grid=grid, limit_folds=int(limit_folds), **training_provenance(rows, DSP))
    _verify_or_write_provenance(out_dir, prov)

    features = extract_all(rows, dsp, workers)
    tasks = _pending_tasks(out_dir, grid, rows, features, dsp, limit_folds)
    _execute_tasks(out_dir, tasks, workers)

    dimension = grid["dimension"]
    summaries = [
        _summarize_setting(out_dir, dimension, states, mixtures, limit_folds)
        for states, mixtures in itertools.product(grid["states"], grid["mixtures"])
    ]
    write_csv(out_dir / "summary.csv", summaries)

    eligible = [item for item in summaries if item["valid_folds"] == limit_folds]
    winner = max(eligible, key=ranking_key) if eligible else None
    write_json(out_dir / "selection.json", dict(winner=winner, inputs=prov))
    return summaries, winner
