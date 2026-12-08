"""Semi-tied covariance comparison using frozen diagonal-HMM soft alignments."""
import argparse
import pickle
from pathlib import Path

import numpy as np

from xltn.artifacts import read_csv, write_csv, write_json
from xltn.bt3 import cv
from xltn.bt3.decoding import final_log_likelihood, final_scores
from xltn.bt3.model import LABELS, train
from xltn.bt3.report import grid_figures, training_curves
from xltn.evaluation import ranking_key
from scipy.special import softmax
from itertools import product
from joblib import Parallel, delayed
import time
from xltn.artifacts import read_json
from xltn.data import fold_records, load_folds
from xltn.evaluation import export_evaluation, prediction


def estimate_transform(cov, mass, floor):
    """Alternate state variances and shared MLLT row updates on training statistics."""
    weights = mass / mass.sum()
    a = np.eye(cov.shape[-1])
    history = []
    for _ in range(51):
        projected = ((a @ cov) * a).sum(axis=-1)
        variance = np.maximum(projected, floor)
        objective = np.linalg.slogdet(a)[1] - .5 * np.sum(weights[:, None] * (
            np.log(variance) + projected / variance))
        history.append(float(objective))
        if len(history) == 51 or (len(history) > 1 and objective - history[-2] < 1e-5):
            break
        for i in range(len(a)):
            scatter = np.einsum('s,sjk->jk', weights / variance[:, i], cov)
            direction = np.linalg.inv(a)[:, i]
            row = np.linalg.solve(scatter, direction)
            a[i] = row / np.sqrt(direction @ row)
    if min(np.diff(history), default=0) < -1e-8 or not np.isfinite(history).all():
        raise ValueError("Invalid training objective")
    return a, variance, history


def adapt(bundle, rows, features):
    dimension, states, mixes = bundle["settings"]
    dsp = bundle["dsp"]
    if set(bundle["training_ids"]) != {r["file_id"] for r in rows}:
        raise ValueError("Wrong training split")
    mass, means, covariance = [], [], []
    for label in LABELS:
        model = bundle["models"][label]
        sequences = []
        for row in rows:
            if row["label_id"] == label:
                fid = row["file_id"]
                for key in [fid, *((fid, w) for w in dsp["training_warps"])]:
                    sequences.append(bundle["scaler"].transform(features[key])[:, :dimension])
        x = np.vstack(sequences)
        post = model.predict_proba(x, lengths=[len(s) for s in sequences])
        for state in range(states):
            conditional = softmax(model._compute_log_weighted_gaussian_densities(x, state), axis=1)
            for mix, weights in enumerate((post[:, state, None] * conditional).T):
                n = weights.sum()
                if n > 1e-10:
                    mean = weights @ x / n
                    residual = x - mean
                    cov = (residual.T * weights) @ residual / n
                else:
                    mean = model.means_[state, mix]
                    cov = np.diag(model.covars_[state, mix])
                mass.append(n)
                means.append(mean)
                covariance.append(cov)
    a, variance, history = estimate_transform(np.array(covariance), np.array(mass),
                                              dsp["hmm_pilot"]["variance_floor"])
    # Express the tied covariances in original scaled MFCC coordinates so that
    # ordinary prediction and Viterbi use the exact same normalized densities.
    inverse = np.linalg.inv(a)
    full = (inverse * variance[:, None, :]) @ inverse.T
    for i, label in enumerate(LABELS):
        model = bundle["models"][label]
        block = slice(i * states * mixes, (i + 1) * states * mixes)
        model.means_ = np.array(means)[block].reshape(states, mixes, dimension)
        model.covariance_type = "full"
        model.covars_ = full[block].reshape(states, mixes, dimension, dimension)
        np.linalg.cholesky(model.covars_)
    bundle["final_state"] = True
    bundle["semi_tied_transform"] = a
    return a, history, mass


def compare_setting(setting, source, out, rows, features, folds, dsp):
    d, s, m = setting
    key = f"D{d}_S{s}_M{m}"
    out.mkdir(parents=True, exist_ok=False)
    original = {r["file_id"]: r for r in read_csv(source / "final_cv" / key / "predictions.csv")}
    paired, predictions = [], []
    start = time.monotonic()
    valid = 0
    for fold in range(5):
        tr, va = fold_records(rows, folds, fold)
        bundle = pickle.loads((source / "cv" / key / f"fold{fold}" / "model.pkl").read_bytes())
        assert bundle["dsp"] == dsp and tuple(bundle["settings"]) == setting
        for r in va:
            old = original[r["file_id"]]
            before = final_scores(bundle, features[r["file_id"]])
            assert int(old["fold_id"]) == fold and LABELS[np.argmax(before)] == old["pred_label_id"]
            np.testing.assert_allclose(max(before), float(old["score_top1"]), atol=1e-8, rtol=0)
        error = ""
        try:
            a, history, mass = adapt(bundle, tr, features)
            np.savez(out / f"fold{fold}.npz", transform=a, objective=history, component_mass=mass)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            error = str(exc)
        for r in va:
            fid = r["file_id"]
            values = [] if error else final_scores(bundle, features[fid])
            rec = prediction(r, values, LABELS, fold, key, error)
            predictions.append(rec)
            paired.append(dict(file_id=fid, speaker=r["speaker_id"], truth=r["label_id"], fold=fold,
                               diagonal=original[fid]["pred_label_id"], semi_tied=rec["pred_label_id"]))
        valid += int(all(r["status"] == "PASS" for r in predictions[-len(va):]))
    assert len(paired) == len({r["file_id"] for r in paired}) == 140
    metrics = export_evaluation(out, predictions, LABELS)
    write_csv(out / "paired.csv", paired)
    return dict(dimension=d, states=s, mixtures=m, correct=sum(r["correct"] for r in predictions),
                valid_folds=valid, parameter_count=5*(s*(m*2*d+m-1)+s-1)+d*(d-1),
                runtime_s=time.monotonic()-start, **{k: metrics[k] for k in
                ("accuracy", "macro_f1", "failure_rate", "failure_count")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("experiments/bt3/c0_vtlp"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--grid", action="store_true")
    mode.add_argument("--fit-selection", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dsp = cv.dsp_config(True, True)
    rows, features = cv.training_data(dsp)
    if args.fit_selection:
        winner = read_json(args.fit_selection)["winner"]
        setting = tuple(winner[k] for k in ("dimension", "states", "mixtures"))
        out = cv.task_path(args.output, "models")
        diagnostics = args.fit_selection.parent.parent / "fit"
        diagnostics.mkdir(exist_ok=False)
        bundle, histories = train(rows, features, setting, dsp)
        training_curves(diagnostics, histories, setting="/".join(map(str, setting)))
        write_json(diagnostics / "diagonal_history.json", histories)
        a, history, mass = adapt(bundle, rows, features)
        np.savez(diagnostics / "semi_tied.npz", transform=a, objective=history, component_mass=mass)
        with out.open("xb") as stream:
            pickle.dump(bundle, stream)
        return
    folds = load_folds(cv.FOLDS, rows)
    if not args.grid:
        print(compare_setting((26, 5, 1), args.source, args.output, rows, features, folds, dsp))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    settings = product((13, 26, 39), (3, 4, 5), (1, 2, 3))
    summaries = Parallel(n_jobs=args.jobs)(delayed(compare_setting)(
        st, args.source, args.output / "D{}_S{}_M{}".format(*st), rows, features, folds, dsp
    ) for st in settings)
    write_csv(args.output / "summary.csv", summaries)
    winner = max((r for r in summaries if r["valid_folds"] == 5), key=ranking_key)
    write_json(args.output / "selection.json", dict(winner=winner, source=str(args.source)))
    grid_figures(args.output, summaries)
    print(winner)


if __name__ == "__main__":
    main()
