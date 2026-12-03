"""BT4 command-line interface: cv | fit | predict."""
import argparse
import os
import pickle
from pathlib import Path

from xltn.artifacts import read_json, write_csv, write_json
from xltn.evaluation import export_evaluation, prediction
from . import cv, data, report
from .model import DIM, LABELS, extract_all, scores, sequence, train

UNRECOGNIZED_FIELDS = ["file_id", "relative_path", "reason", "status", "pred_label_id", "pred_word", "error"]


def _validate_selection(selected, rows):
    """Verify selection.json has a valid 5-fold winner and matching training provenance."""
    winner = selected.get("winner")
    if not winner:
        raise ValueError("Selection file has no eligible winner.")
    if winner.get("dimension") != DIM:
        raise ValueError(f"Selection winner requires dimension={DIM}, got {winner.get('dimension')!r}")
    if winner.get("valid_folds") != cv.N_FOLDS:
        raise ValueError(f"Selection requires valid_folds={cv.N_FOLDS}, got {winner.get('valid_folds')!r}")

    saved_inputs = selected.get("inputs")
    if not isinstance(saved_inputs, dict):
        raise ValueError("Selection file is missing 'inputs' provenance.")
    if saved_inputs.get("limit_folds") != cv.N_FOLDS:
        raise ValueError(f"Selection provenance requires limit_folds={cv.N_FOLDS}, got {saved_inputs.get('limit_folds')!r}")

    current_inputs = cv.training_provenance(rows, cv.DSP)
    mismatched = [key for key, value in current_inputs.items() if saved_inputs.get(key) != value]
    if mismatched:
        raise ValueError(f"Fit provenance mismatch with selection.json on {mismatched}. Re-run CV before fit.")
    return winner, saved_inputs


def _build_fit_summary(history):
    return {
        label_id: dict(
            attempts=len(attempts),
            retries=len(attempts) - 1,
            em_updates=attempts[-1]["em_updates"],
            stopping=attempts[-1]["stopping_reason"],
            final_ll=attempts[-1]["final_total_log_likelihood"],
            occupancy_warning=attempts[-1].get("occupancy_warning", ""),
        )
        for label_id, attempts in history.items()
    }


def cmd_fit(selection, output, workers):
    """Refit the CV winner on all 20 speakers and export model, provenance, and EM artifacts."""
    selected = read_json(selection)
    dsp = read_json(cv.DSP)
    word_names = data.load_labels()
    rows = data.validate_train(data.build_rows(data.TRAIN_ROOT / "train", word_names), word_names)
    winner, saved_inputs = _validate_selection(selected, rows)

    settings = (winner["states"], winner["mixtures"])
    features = extract_all(rows, dsp, workers)
    bundle, history = train(rows, features, settings, dsp, keep_history=True)
    if set(bundle["models"]) != set(LABELS):
        raise SystemExit(f"Refit incomplete: {sorted(set(LABELS) - set(bundle['models']))}")

    bundle["inputs"] = saved_inputs
    bundle["selection_winner"] = winner

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.pkl").write_bytes(pickle.dumps(bundle))
    write_json(out_dir / "provenance.json", dict(winner=winner, inputs=saved_inputs))
    write_json(out_dir / "fit_summary.json", _build_fit_summary(history))

    csv_path = report.export_em_history(out_dir, history, word_names)
    report.em_curves(out_dir, history, word_names, history_csv=csv_path)
    report.em_selected_curves(out_dir, history, word_names, history_csv=csv_path, settings=settings)
    print("model saved", out_dir / "model.pkl")


def _write_unrecognized(out_dir, unrecognized, records):
    by_id = {record["file_id"]: record for record in records}
    rows = [
        dict(
            file_id=row["file_id"],
            relative_path=row["relative_path"],
            reason=row["filename_error"],
            status=by_id[row["file_id"]]["status"],
            pred_label_id=by_id[row["file_id"]]["pred_label_id"],
            pred_word=by_id[row["file_id"]]["pred_word"],
            error=by_id[row["file_id"]]["error"],
        )
        for row in unrecognized
    ]
    write_csv(out_dir / "unrecognized_filenames.csv", rows, UNRECOGNIZED_FIELDS)


def cmd_predict(model, wav_root, output, strict_speaker):
    """Recognize all WAVs under wav_root, isolating audio failures and unrecognized filenames."""
    bundle = pickle.loads(Path(model).read_bytes())
    word_names = data.load_labels()
    rows, unrecognized = data.build_predict_rows(wav_root, word_names, strict_speaker)
    for warning in data.warn_dataset(rows, word_names):
        print("WARNING:", warning, flush=True)

    run_id = Path(model).parent.name
    records, feats_by_id = [], {}
    for row in rows:
        try:
            feats = sequence(row["path"], bundle["dsp"])
            feats_by_id[row["file_id"]] = feats
            records.append(prediction(row, scores(bundle, feats), LABELS, -1, run_id))
        except (OSError, RuntimeError, ValueError, ArithmeticError) as exc:
            records.append(prediction(row, [], LABELS, -1, run_id, f"{type(exc).__name__}: {exc}"))

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = export_evaluation(out_dir, records, LABELS)
    for record in records:
        record["true_word"] = word_names.get(record["true_label_id"], "")
        record["pred_word"] = word_names.get(record["pred_label_id"], "")
    write_csv(out_dir / "predictions_named.csv", records)
    if unrecognized:
        _write_unrecognized(out_dir, unrecognized, records)

    report.confusion(out_dir, metrics["confusion_counts"], word_names, metrics["accuracy"])
    picked = report.viterbi_paths(out_dir, bundle, rows, records, word_names, features=feats_by_id)
    acc_str = "N/A" if metrics["accuracy"] is None else f"{100.0 * metrics['accuracy']:.2f}%"
    print(
        f"accuracy {acc_str} ({metrics['n_labeled']} labeled, {metrics['n_unknown_truth']} unknown-name, "
        f"fail={metrics['failure_count']})  viterbi samples: {picked}"
    )


def _build_parser():
    parser = argparse.ArgumentParser(prog="python -m xltn.bt4.cli", description="BT4 isolated-word GMM-HMM recognizer")
    subparsers = parser.add_subparsers(dest="command", required=True)

    cv_parser = subparsers.add_parser("cv", help="run 5-fold speaker-disjoint cross-validation")
    cv_parser.add_argument("--output", required=True, help="directory for CV checkpoints and summaries")
    cv_parser.add_argument("--config", default=str(cv.GRID), help="path to BT4 grid JSON")
    cv_parser.add_argument("--workers", type=int, help="parallel worker processes")

    fit_parser = subparsers.add_parser("fit", help="refit the CV winner on all 20 training speakers")
    fit_parser.add_argument("--selection", required=True, help="path to CV selection.json")
    fit_parser.add_argument("--output", required=True, help="directory for model.pkl and EM artifacts")
    fit_parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))

    predict_parser = subparsers.add_parser("predict", help="recognize WAVs and export metrics, confusion, and Viterbi")
    predict_parser.add_argument("--model", required=True, help="path to trained model.pkl")
    predict_parser.add_argument("--wav-root", required=True, help="directory containing speaker subfolders / WAVs")
    predict_parser.add_argument("--output", required=True, help="directory for predictions and figures")
    predict_parser.add_argument("--loose-speaker", action="store_true", help="do not require filename prefix == folder")
    return parser


def main():
    args = _build_parser().parse_args()
    if args.command == "cv":
        summaries, winner = cv.run(args.output, args.config, workers=args.workers)
        report.grid_heatmap(args.output, summaries)
        print("winner:", winner)
    elif args.command == "fit":
        cmd_fit(args.selection, args.output, args.workers)
    else:
        cmd_predict(args.model, args.wav_root, args.output, not args.loose_speaker)


if __name__ == "__main__":
    main()
