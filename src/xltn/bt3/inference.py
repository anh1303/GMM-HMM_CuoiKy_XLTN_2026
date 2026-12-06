"""Refit a selected configuration, then predict from a self-contained bundle."""
import os
from pathlib import Path
import pickle
import tempfile

from xltn.artifacts import read_csv, read_json, write_csv, write_json
from xltn.evaluation import prediction
from .cv import dsp_config, provenance, task_path, training_data
from .decoding import final_scores
from .rescore import decoder_signature
from .model import LABELS, scores, sequence, train


def fit(selection, output):
    selected = read_json(selection)
    winner = selected["winner"]
    center_c0 = selected["inputs"].get("center_c0", False)
    if selected.get("final_state") and selected.get("decoder_sha256") != decoder_signature():
        raise ValueError("Final-state decoder differs from the one used for selection")
    if not winner or winner["valid_folds"] != 5 or selected["inputs"] != provenance(center_c0, selected["inputs"].get("vtlp", False)):
        raise ValueError("Selection requires five valid folds and matching training inputs")
    path = task_path(output, "models")
    if path.suffix != ".pkl" or path.exists():
        raise ValueError("Choose a fresh .pkl model path")
    diagnostics = Path("experiments/bt3") / path.relative_to(Path("models/bt3").resolve()).with_suffix("") / "fit"
    diagnostics.mkdir(parents=True, exist_ok=False)
    dsp = dsp_config(center_c0, selected["inputs"].get("vtlp", False))
    rows, features = training_data(dsp)
    settings = tuple(winner[k] for k in ("dimension", "states", "mixtures"))
    model, histories = train(rows, features, settings, dsp)
    write_json(diagnostics / "history.json", histories)
    write_json(diagnostics / "selection.json", selected)
    if set(model["models"]) != set(LABELS):
        raise ValueError(f"Incomplete refit. See {diagnostics}/history.json")
    model["inputs"] = selected["inputs"]
    if selected.get("final_state"):
        model["final_state"] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        pickle.dump(model, tmp)
        tmp.flush()
        os.link(tmp.name, path)
    return diagnostics, histories


def input_path(row):
    path = Path(row["relative_path"]).resolve()
    if not path.is_relative_to(Path.cwd()):
        raise ValueError("Manifest path outside repository")
    return path


def predict(model_path, manifest, output, allow_official_test=False, *, final_state=False):
    rows = read_csv(manifest)
    if not rows or len({r["file_id"] for r in rows}) != len(rows):
        raise ValueError("Expected a nonempty manifest with unique file IDs")
    test_root = Path("Data/Dataset_vowels/NguyenAmKiemThu-16k").resolve()
    if not allow_official_test and any(
        r.get("split") not in ("train", "validation") or input_path(r).is_relative_to(test_root)
        for r in rows
    ):
        raise ValueError("Official/non-development data require --allow-official-test")
    bundle = pickle.loads(Path(model_path).read_bytes())
    if bundle["labels"] != LABELS or set(bundle["models"]) != set(LABELS):
        raise ValueError("Expected a complete BT3 model bundle")
    records = []
    final_state = final_state or bundle.get("final_state", False)
    score_recording = final_scores if final_state else scores
    for row in rows:
        try:
            features = sequence(input_path(row), bundle["dsp"])
            record = prediction(row, score_recording(bundle, features), LABELS, -1, Path(model_path).stem)
        except (OSError, RuntimeError, ValueError, ArithmeticError) as exc:
            record = prediction(row, [], LABELS, -1, Path(model_path).stem, str(exc))
        records.append(record)
    dest = task_path(output, "experiments")
    dest.mkdir(parents=True, exist_ok=False)
    write_csv(dest / "predictions.csv", records)
    if final_state:
        write_json(dest / "decoding.json", {"final_state": True})
