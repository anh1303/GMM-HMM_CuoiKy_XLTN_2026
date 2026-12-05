"""Training-only BT3 checks. Uses tracked WAVs, with outputs isolated in temporary space."""
from pathlib import Path
import os
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from xltn.artifacts import read_csv, read_json, write_csv
from xltn.bt3 import cv, inference, report
from xltn.bt3.model import LABELS, scores, sequence, train
from xltn.data import fold_records, load_folds


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dsp = read_json(cv.DSP)
        rows, cls.features = cv.training_data(cls.dsp)
        cls.tr, cls.va = fold_records(rows, load_folds(cv.FOLDS, rows), 0)

    def test_c0_centering_is_per_recording_and_preserves_dynamics(self):
        centered = cv.dsp_config(center_c0=True)
        for row in self.va[:2]:
            original = self.features[row["file_id"]]
            actual = sequence(row["relative_path"], centered)
            np.testing.assert_allclose(actual[:, 0], original[:, 0] - original[:, 0].mean())
            np.testing.assert_array_equal(actual[:, 1:], original[:, 1:])
            self.assertAlmostEqual(actual[:, 0].mean(), 0.0)
        self.assertNotIn("center_c0", cv.dsp_config()["mfcc"])

    def test_only_final_returned_occupancy_failures_are_warnings(self):
        reason = "component_occupancy_below_one_frame"
        failed = {"status": "FAIL", "error": reason}
        rows = [dict(file_id=label, label_id=label) for label in LABELS]
        features = {label: np.ones((4, 13)) for label in LABELS}
        for final, accepted in [
            ((object(), failed), True),
            ((object(), {"status": "FAIL", "error": "invalid_model"}), False),
            (ValueError(reason), False),
        ]:
            attempts = [(object(), failed), final] * len(LABELS)
            with self.subTest(final=final), patch("xltn.bt3.model.fit_gmmhmm", side_effect=attempts):
                bundle, history = train(rows, features, (13, 3, 1), self.dsp)
                self.assertEqual(set(bundle["models"]), set(LABELS) if accepted else set())
                for first, last in history.values():
                    self.assertEqual(first, failed)
                    self.assertEqual(last["status"], "PASS" if accepted else "FAIL")
                    self.assertEqual(last.get("occupancy_warning"), reason if accepted else None)

    def test_pilot_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "D13_S3_M1/fold0"
            args = (dest, 0, self.tr, self.va, self.features, (13, 3, 1), self.dsp)
            cv.checkpoint(*args)
            with patch.object(cv, "train", side_effect=AssertionError("retrained completed fold")):
                cv.checkpoint(*args)
            rows = read_csv(dest / "predictions.csv")
            self.assertEqual((len(rows), sum(r["correct"] == "True" for r in rows)), (30, 26))
            bundle = pickle.loads((dest / "model.pkl").read_bytes())
            self.assertEqual(bundle["training_ids"], [r["file_id"] for r in self.tr])
            expected_mean = np.vstack([self.features[k] for k in bundle["training_ids"]]).mean(axis=0)
            np.testing.assert_allclose(bundle["scaler"].mean_, expected_mean)
            emitted = rows[0]
            saved_scores = scores(bundle, self.features[emitted["file_id"]])
            self.assertAlmostEqual(max(saved_scores), float(emitted["score_top1"]))
            self.assertEqual(LABELS[np.argmax(saved_scores)], emitted["pred_label_id"])

    def test_incomplete_fold_keeps_every_validation_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "D13_S3_M1/fold0"
            with patch.object(cv, "train", return_value=({"models": {}}, {})):
                cv.checkpoint(dest, 0, self.tr, self.va, self.features, (13, 3, 1), self.dsp)
            self.assertFalse(read_json(dest / "status.json")["valid"])
            self.assertFalse((dest / "model.pkl").exists())
            metrics = read_json(dest / "metrics.json")
            self.assertEqual((metrics["n_labeled"], metrics["failure_count"]), (30, 30))

    def test_test_split_rejected_before_opening_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.csv"
            write_csv(manifest, [dict(self.va[0], split="test")])
            with self.assertRaisesRegex(ValueError, "allow-official-test"):
                inference.predict("absent.pkl", manifest, "experiments/bt3/unused")

    def test_failure_retained_in_evaluation(self):
        from xltn.evaluation import prediction
        rows = [prediction(self.va[0], [], LABELS, 0, "smoke", "unreadable WAV")]
        with tempfile.TemporaryDirectory() as tmp:
            old = Path.cwd()
            try:
                os.chdir(tmp)
                write_csv("predictions.csv", rows)
                out = Path("experiments/bt3/smoke")
                report.evaluate("predictions.csv", out)
                metrics = read_json(out / "metrics.json")
                self.assertEqual(metrics["failure_count"], 1)
                self.assertEqual(metrics["accuracy"], 0)
                matrix = np.array(metrics["confusion_counts"])
                self.assertEqual(matrix.sum(), matrix[:, -1].sum())
                self.assertTrue((out / "confusion.png").is_file())
            finally:
                os.chdir(old)
