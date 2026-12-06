import unittest
from unittest.mock import patch

import numpy as np

from xltn.bt3 import cv
from xltn.bt3.model import LABELS, train
from xltn.features import warp_power_spectrum


class VtlpTests(unittest.TestCase):
    def test_warp_moves_spectral_peak_and_keeps_frequency_endpoints(self):
        power = np.zeros((2, 257))
        power[:, [0, 80, -1]] = [0.1, 1.0, 0.2]
        for factor in (0.95, 1.0, 1.05):
            warped = warp_power_spectrum(power, 16000, 512, factor)
            np.testing.assert_array_equal(warped.argmax(axis=1), [round(80 * factor)] * 2)
            np.testing.assert_array_equal(warped[:, [0, -1]], power[:, [0, -1]])

    def test_only_training_ids_supply_views_to_scaler_and_hmms(self):
        dsp = cv.dsp_config(center_c0=True, vtlp=True)
        rows = [dict(file_id=label, label_id=label) for label in LABELS]
        features = {}
        for label in LABELS + ["held_out"]:
            for key, value in [(label, 0), ((label, 0.95), 1), ((label, 1.05), 2)]:
                features[key] = np.full((5, 13), 100 if label == "held_out" else value)
        with patch("xltn.bt3.model.fit_gmmhmm", return_value=(object(), {"status": "PASS"})) as fit:
            bundle, _ = train(rows, features, (13, 3, 1), dsp)
        np.testing.assert_array_equal(bundle["scaler"].mean_, np.ones(13))
        self.assertEqual(bundle["training_ids"], LABELS)
        self.assertEqual(fit.call_count, 5)
        for call in fit.call_args_list:
            self.assertEqual([x.shape for x in call.args[0]], [(5, 13)] * 3)
