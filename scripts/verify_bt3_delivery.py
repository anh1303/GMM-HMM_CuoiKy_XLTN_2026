"""Audit the packaged BT3 run from the repository root."""
import itertools
import pickle
import random
from pathlib import Path

import numpy as np

from xltn.artifacts import read_csv, read_json, sha256
from xltn.bt3.decoding import final_scores, final_viterbi
from xltn.bt3.model import LABELS, sequence
from xltn.data import load_folds, read_manifest

RUN = Path("experiments/bt3/semi_tied_full")
CASE = RUN / "additional/D26_S3_M3"
MODEL = Path("models/bt3/semi_tied_D26_S3_M3.pkl")
MANIFESTS = Path("preflight/manifests")


def audit():
    for name, digest in read_json("configs/bt3/evidence_hashes.json").items():
        assert sha256(name) == digest, name
    train = read_manifest(MANIFESTS / "train_vowels.csv", Path.cwd())
    test = read_csv(MANIFESTS / "test_vowels_integrity.csv")
    for r in test:
        assert sha256(r["relative_path"]) == r["sha256"]
    speakers = lambda rows: {Path(r["relative_path"]).parent.name for r in rows}
    assert (len(train), len(test), len(speakers(train)), len(speakers(test))) == (140, 70, 28, 14)
    assert speakers(train).isdisjoint(speakers(test))
    folds = load_folds(MANIFESTS / "proposed_vowel_folds.csv", train)
    truth = {r["file_id"]: r["label_id"] for r in train}
    summary = read_csv(RUN / "cv/summary.csv")
    settings = set()
    for r in summary:
        d, s, m = (int(r[k]) for k in ("dimension", "states", "mixtures"))
        settings.add((d, s, m))
        rows = read_csv(RUN / f"cv/D{d}_S{s}_M{m}/predictions.csv")
        assert len(rows) == len(train) and {p["file_id"] for p in rows} == folds.keys()
        assert all(int(p["fold_id"]) == folds[p["file_id"]] and p["true_label_id"] == truth[p["file_id"]]
                   and p["status"] == "PASS" for p in rows)
        correct = sum(p["true_label_id"] == p["pred_label_id"] for p in rows)
        assert int(r["valid_folds"]) == 5 and correct == int(r["correct"])
        np.testing.assert_allclose(correct / len(rows), float(r["accuracy"]))
        if (d, s, m) == (26, 3, 3):
            assert correct == 134
    assert len(summary) == 27 and settings == set(itertools.product((13, 26, 39), (3, 4, 5), (1, 2, 3)))
    for path, expected in ((RUN / "cv/selection.json", (26,4,1)), (CASE / "config/requested.json", (26,3,3))):
        winner = read_json(path)["winner"]
        assert tuple(winner[k] for k in ("dimension","states","mixtures")) == expected
    bundle = pickle.loads(MODEL.read_bytes())
    assert bundle["settings"] == (26, 3, 3) and bundle["final_state"]
    assert bundle["dsp"]["mfcc"]["center_c0"] and bundle["dsp"]["training_warps"] == [0.95, 1.05]
    assert sorted(bundle["training_ids"]) == sorted(folds)
    assert list(bundle["labels"]) == LABELS and set(bundle["models"]) == set(LABELS)
    with np.load(CASE / "fit/semi_tied.npz") as fit:
        np.testing.assert_array_equal(fit["transform"], bundle["semi_tied_transform"])
        assert fit["transform"].shape == (26,26) and np.all(np.diff(fit["objective"]) >= -1e-8)
    for hmm in bundle["models"].values():
        assert hmm.covariance_type == "full" and hmm.covars_.shape == (3,3,26,26)
        np.linalg.cholesky(hmm.covars_)
    saved = read_csv(CASE / "test_predictions/predictions.csv")
    assert saved == read_csv(CASE / "test_evaluation/predictions.csv")
    by_id = {r["file_id"]:r for r in test}
    assert len(saved) == len(by_id) == 70 and {r["file_id"] for r in saved} == by_id.keys()
    counts = np.zeros((5,6), dtype=int)
    plots = CASE / "viterbi_test5"
    chosen = random.Random(42).sample(sorted(by_id), 5)
    assert read_json(plots / "selection.json")["ids"] == chosen
    paths = read_csv(plots / "states.csv")
    assert {r["file_id"] for r in paths} == set(chosen)
    for row in saved:
        fid = row["file_id"]
        sample = by_id[fid]
        x = sequence(sample["relative_path"], bundle["dsp"])
        scores = final_scores(bundle, x)
        winner = LABELS[np.argmax(scores)]
        assert row["status"] == "PASS" and winner == row["pred_label_id"]
        assert row["true_label_id"] == sample["label_id"] == Path(sample["relative_path"]).stem
        assert row["correct"] == str(winner == sample["label_id"])
        np.testing.assert_allclose(max(scores), float(row["score_top1"]), rtol=1e-8)
        counts[LABELS.index(sample["label_id"]), LABELS.index(winner)] += 1
        if fid in chosen:
            frames = bundle["scaler"].transform(x)[:, :26]
            _, path = final_viterbi(bundle["models"][winner], frames)
            rows = [r for r in paths if r["file_id"] == fid]
            assert path[-1] == 2 and [int(r["frame"]) for r in rows] == list(range(len(x)))
            np.testing.assert_array_equal(path + 1, [int(r["state"]) for r in rows])
    metrics = read_json(CASE / "test_evaluation/metrics.json")
    np.testing.assert_array_equal(counts, metrics["confusion_counts"])
    table = read_csv(CASE / "test_evaluation/confusion_counts.csv")
    np.testing.assert_array_equal(counts, [[int(r[k]) for k in [*LABELS,"FAIL"]] for r in table])
    assert counts.trace() == 69 and counts[0,3] == 1 and metrics["failure_count"] == 0
    np.testing.assert_allclose(metrics["accuracy"], 69 / 70)
    print("Verified 27 settings, 140 OOF rows per setting, 70 Test scores and five Viterbi paths.")


if __name__ == "__main__":
    audit()
