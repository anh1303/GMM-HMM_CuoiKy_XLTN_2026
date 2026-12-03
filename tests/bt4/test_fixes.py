"""Regression and contract tests for BT4 validation, provenance, resilience, and reporting."""
import csv
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest

from xltn.artifacts import read_json
from xltn.bt4 import cli, cv, data, model, report

DSP = read_json("configs/dsp_baseline.json")
TRAIN_DIR = data.TRAIN_ROOT / "train"


def _find_model():
    for candidate in (Path("models/bt4/final_verified/model.pkl"), Path("models/bt4/final/model.pkl")):
        if candidate.exists():
            return candidate
    pytest.skip("Need a trained BT4 model under models/bt4/")


def _copy_sample_wavs(dst_dir, speaker="A", indices=(1, 2, 3, 4, 5, 6)):
    speaker_dir = dst_dir / speaker
    speaker_dir.mkdir(parents=True, exist_ok=True)
    for idx in indices:
        src = TRAIN_DIR / speaker / f"{speaker}{idx:02d}.wav"
        shutil.copy2(src, speaker_dir / src.name)
    return speaker_dir


def _make_attempt(status="PASS", error="", reg_factor=1, stopping="map_parameter_stable",
                  ll0=-900.0, ll1=-800.0, states=8, mixtures=3, occupancy_warning=""):
    attempt = {
        "status": status,
        "error": error,
        "regularization_factor": reg_factor,
        "stopping_reason": stopping,
        "em_updates": 1,
        "states": states,
        "mixtures": mixtures,
        "final_total_log_likelihood": ll1,
        "history": [
            {
                "em_updates": 0,
                "total_log_likelihood": ll0,
                "log_likelihood_per_frame": ll0 / 100.0,
                "delta_ll_per_frame": None,
                "max_parameter_change": None,
                "min_mixture_effective_frames": 5.0,
            },
            {
                "em_updates": 1,
                "total_log_likelihood": ll1,
                "log_likelihood_per_frame": ll1 / 100.0,
                "delta_ll_per_frame": (ll1 - ll0) / 100.0,
                "max_parameter_change": 0.001,
                "min_mixture_effective_frames": 5.0,
            },
        ],
    }
    if occupancy_warning:
        attempt["occupancy_warning"] = occupancy_warning
    return attempt


def _make_fake_history(with_retry_on=None, states=8, mixtures=3):
    history = {}
    for label_id in model.LABELS:
        if label_id == with_retry_on:
            history[label_id] = [
                _make_attempt(status="FAIL", error="component_occupancy_below_one_frame",
                              stopping="iteration_cap", ll0=-1200.0, ll1=-1000.0, states=states, mixtures=mixtures),
                _make_attempt(status="PASS", reg_factor=10, ll0=-1100.0, ll1=-950.0,
                              states=states, mixtures=mixtures,
                              occupancy_warning="component_occupancy_below_one_frame"),
            ]
        else:
            history[label_id] = [_make_attempt(states=states, mixtures=mixtures)]
    return history


def test_validate_train_rejects_missing_and_duplicate_pairs():
    labels = data.load_labels()
    rows = data.build_rows(TRAIN_DIR, labels)
    data.validate_train(rows, labels)

    with pytest.raises(ValueError, match="(?i)missing|1040|pair"):
        data.validate_train(rows[:-1], labels)

    dup = rows[:-1] + [dict(rows[0], file_id="A01_dup")]
    with pytest.raises(ValueError, match="(?i)duplicate|missing|pair"):
        data.validate_train(dup, labels)

    warnings = data.warn_dataset(rows[:5], labels)
    assert isinstance(warnings, list) and len(warnings) > 0


def test_predict_continues_on_empty_and_corrupt_wav(tmp_path):
    model_path = _find_model()
    wav_root = tmp_path / "wavs"
    speaker_dir = _copy_sample_wavs(wav_root, "A", (1, 2, 3, 4, 5, 6))
    (speaker_dir / "A07.wav").write_bytes(b"")
    (speaker_dir / "A08.wav").write_bytes(b"NOT_A_WAV_HEADER_1234567890")

    out_dir = tmp_path / "pred_out"
    cli.cmd_predict(str(model_path), str(wav_root), str(out_dir), strict_speaker=True)

    with (out_dir / "predictions.csv").open(encoding="utf-8") as stream:
        preds = list(csv.DictReader(stream))
    assert len(preds) == 8
    by_id = {row["file_id"]: row for row in preds}
    assert by_id["A07"]["status"] == "FAIL"
    assert by_id["A08"]["status"] == "FAIL"
    assert sum(row["status"] == "PASS" for row in preds) == 6

    metrics = read_json(out_dir / "metrics.json")
    assert metrics["n_samples"] == 8
    assert metrics["n_labeled"] == 8
    assert metrics["failure_count"] == 2
    assert metrics["accuracy"] <= 6 / 8 + 1e-9
    assert (out_dir / "viterbi_paths.png").is_file()
    assert (out_dir / "confusion.png").is_file()


def test_viterbi_skips_failed_rows_and_handles_all_failed(tmp_path):
    model_path = _find_model()
    bundle = pickle.loads(model_path.read_bytes())
    names = data.load_labels()
    wav_root = tmp_path / "wavs"
    _copy_sample_wavs(wav_root, "A", (1, 2, 3, 4, 5, 6))
    rows = data.build_rows(wav_root, names)

    preds = [
        dict(file_id=row["file_id"], status="FAIL", pred_label_id="", correct=False)
        if idx < 4
        else dict(file_id=row["file_id"], status="PASS", pred_label_id=row["label_id"], correct=True)
        for idx, row in enumerate(rows)
    ]
    picked = report.viterbi_paths(tmp_path / "vit_ok", bundle, rows, preds, names, k=5, seed=0)
    assert set(picked) == {rows[4]["file_id"], rows[5]["file_id"]}
    assert (tmp_path / "vit_ok" / "viterbi_paths.png").is_file()

    all_fail = [dict(file_id=row["file_id"], status="FAIL", pred_label_id="", correct=False) for row in rows]
    assert report.viterbi_paths(tmp_path / "vit_empty", bundle, rows, all_fail, names, k=5, seed=0) == []


def test_confusion_plot_includes_fail_column(tmp_path, monkeypatch):
    names = data.load_labels()
    num_classes = len(model.LABELS)
    matrix = np.zeros((num_classes, num_classes + 1), dtype=int)
    matrix[0, 0] = 5
    matrix[1, 2] = 2
    matrix[3, num_classes] = 3

    captured = {}
    orig_imshow = report.plt.Axes.imshow

    def spy_imshow(self, data_array, *args, **kwargs):
        captured["shape"] = np.asarray(data_array).shape
        captured["total"] = int(np.asarray(data_array).sum())
        return orig_imshow(self, data_array, *args, **kwargs)

    monkeypatch.setattr(report.plt.Axes, "imshow", spy_imshow)
    report.confusion(tmp_path, matrix.tolist(), names, accuracy=0.5)
    assert captured["shape"] == (num_classes, num_classes + 1)
    assert captured["total"] == int(matrix.sum())
    assert (tmp_path / "confusion.png").is_file()


def test_cv_provenance_blocks_mismatch_and_records_runtime(tmp_path):
    grid_path = tmp_path / "grid.json"
    grid_path.write_text(json.dumps({"dimension": 39, "states": [3], "mixtures": [1]}), encoding="utf-8")
    out_dir = tmp_path / "cv_run"

    summaries, _ = cv.run(out_dir, grid_path=grid_path, workers=1, limit_folds=1)
    assert (out_dir / "provenance.json").is_file()
    assert summaries[0]["runtime_s"] > 0.0

    summaries_resumed, _ = cv.run(out_dir, grid_path=grid_path, workers=1, limit_folds=1)
    assert summaries_resumed[0]["runtime_s"] > 0.0

    grid_path.write_text(json.dumps({"dimension": 39, "states": [4], "mixtures": [1]}), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)provenance|changed|fresh"):
        cv.run(out_dir, grid_path=grid_path, workers=1, limit_folds=1)


def test_em_history_export_and_selected_plot(tmp_path):
    names = data.load_labels()
    history = _make_fake_history(with_retry_on="VC001", states=4, mixtures=1)

    csv_path = report.export_em_history(tmp_path, history, names)
    assert csv_path.is_file()
    with csv_path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    vc1_rows = [row for row in rows if row["label_id"] == "VC001"]
    assert {row["attempt"] for row in vc1_rows} == {"0", "1"}
    assert len(vc1_rows) == 4

    report.em_curves(tmp_path, history, names)
    report.em_selected_curves(tmp_path, history, names, settings=(4, 1))
    assert (tmp_path / "em_convergence.png").is_file()
    assert (tmp_path / "em_selected.png").is_file()


def test_cv_rejects_invalid_grid_dimension_and_values(tmp_path):
    for bad_grid in (
        {"dimension": 13, "states": [3], "mixtures": [1]},
        {"dimension": 26, "states": [3], "mixtures": [1]},
        {"states": [3], "mixtures": [1]},
        {"dimension": 39, "states": [], "mixtures": [1]},
        {"dimension": 39, "states": [3], "mixtures": [0]},
        {"dimension": 39, "states": [3, 3], "mixtures": [1]},
    ):
        grid_file = tmp_path / "bad_grid.json"
        grid_file.write_text(json.dumps(bad_grid), encoding="utf-8")
        with pytest.raises(ValueError, match="(?i)dimension|grid|states|mixtures"):
            cv.run(tmp_path / "out_bad", grid_path=grid_file, workers=1, limit_folds=1)


def test_fit_verifies_selection_provenance_and_attaches_to_model(tmp_path, monkeypatch):
    labels = data.load_labels()
    rows = data.validate_train(data.build_rows(TRAIN_DIR, labels), labels)
    prov = cv.provenance(rows, cv.GRID, cv.DSP, cv.N_FOLDS)
    base_winner = {"dimension": 39, "states": 8, "mixtures": 3, "valid_folds": 5}

    fake_bundle = {
        "models": {label_id: object() for label_id in model.LABELS},
        "scaler": None,
        "settings": (8, 3),
        "dsp": DSP,
        "labels": model.LABELS,
        "training_ids": [row["file_id"] for row in rows],
    }
    fake_hist = _make_fake_history(states=8, mixtures=3)
    monkeypatch.setattr(cli, "extract_all", lambda r, d, w: {})
    monkeypatch.setattr(cli, "train", lambda r, f, s, d, keep_history=True: (dict(fake_bundle), fake_hist))

    sel_missing = tmp_path / "sel_missing.json"
    sel_missing.write_text(json.dumps({"winner": base_winner}), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)provenance|inputs"):
        cli.cmd_fit(str(sel_missing), str(tmp_path / "fit_missing"), workers=1)

    sel_inc = tmp_path / "sel_inc.json"
    sel_inc.write_text(json.dumps({"winner": dict(base_winner, valid_folds=4), "inputs": prov}), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)fold|valid_folds"):
        cli.cmd_fit(str(sel_inc), str(tmp_path / "fit_inc"), workers=1)

    tampered_prov = json.loads(json.dumps(prov))
    tampered_prov["dsp_sha256"] = "0" * 64
    sel_mismatch = tmp_path / "sel_mismatch.json"
    sel_mismatch.write_text(json.dumps({"winner": base_winner, "inputs": tampered_prov}), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)provenance|mismatch|dsp"):
        cli.cmd_fit(str(sel_mismatch), str(tmp_path / "fit_mismatch"), workers=1)

    sel_ok = tmp_path / "sel_ok.json"
    sel_ok.write_text(json.dumps({"winner": base_winner, "inputs": prov}), encoding="utf-8")
    fit_out = tmp_path / "fit_ok"
    cli.cmd_fit(str(sel_ok), str(fit_out), workers=1)
    saved_bundle = pickle.loads((fit_out / "model.pkl").read_bytes())
    assert saved_bundle["inputs"] == prov
    assert (fit_out / "provenance.json").is_file()


def test_predict_handles_unrecognized_filename_separately_from_wav_error(tmp_path):
    model_path = _find_model()
    wav_root = tmp_path / "mixed_test"
    speaker_dir = _copy_sample_wavs(wav_root, "A", (1, 2, 3, 4, 5))
    (speaker_dir / "A06.wav").write_bytes(b"BROKEN_WAV")
    shutil.copy2(TRAIN_DIR / "A" / "A01.wav", speaker_dir / "bad_name.wav")

    out_dir = tmp_path / "pred_mixed"
    cli.cmd_predict(str(model_path), str(wav_root), str(out_dir), strict_speaker=True)

    metrics = read_json(out_dir / "metrics.json")
    assert metrics["n_samples"] == 7
    assert metrics["n_labeled"] == 6
    assert metrics["n_unknown_truth"] == 1
    assert metrics["failure_count"] == 1
    assert sum(sum(row) for row in metrics["confusion_counts"]) == 6

    with (out_dir / "predictions_named.csv").open(encoding="utf-8") as stream:
        by_id = {row["file_id"]: row for row in csv.DictReader(stream)}
    assert set(by_id) == {"A01", "A02", "A03", "A04", "A05", "A06", "bad_name"}
    assert by_id["bad_name"]["true_label_id"] == ""
    assert by_id["bad_name"]["true_word"] == ""
    assert by_id["bad_name"]["correct"] == ""
    assert by_id["bad_name"]["status"] == "PASS"
    assert by_id["bad_name"]["pred_label_id"] in model.LABELS
    assert by_id["A06"]["status"] == "FAIL"
    assert by_id["A06"]["true_label_id"] == "VC006"

    unrec_csv = out_dir / "unrecognized_filenames.csv"
    assert unrec_csv.is_file()
    with unrec_csv.open(encoding="utf-8") as stream:
        unrec_rows = list(csv.DictReader(stream))
    assert len(unrec_rows) == 1
    assert unrec_rows[0]["file_id"] == "bad_name"
    assert (out_dir / "confusion.png").is_file()
    assert (out_dir / "viterbi_paths.png").is_file()

    only_bad = tmp_path / "only_bad"
    only_bad.mkdir()
    shutil.copy2(TRAIN_DIR / "A" / "A01.wav", only_bad / "bad_name.wav")
    out_only = tmp_path / "pred_only_bad"
    cli.cmd_predict(str(model_path), str(only_bad), str(out_only), strict_speaker=True)
    m_only = read_json(out_only / "metrics.json")
    assert m_only["n_samples"] == 1 and m_only["n_labeled"] == 0 and m_only["n_unknown_truth"] == 1
    assert m_only["accuracy"] is None
    assert (out_only / "viterbi_paths.png").is_file()
