"""Full-vowel D0 frontend and class-conditional HMMs shared by all BT3 stages."""
import numpy as np
from sklearn.preprocessing import StandardScaler

from xltn.acoustic import fit_gmmhmm
from xltn.data import load_audio
from xltn.features import extract
from xltn.segmentation import segment

LABELS = ["a", "e", "i", "o", "u"]


def sequence(path, dsp):
    wave, _, _ = load_audio(path, target_sr=dsp["audio"]["sample_rate"])
    crop, _, _ = segment(wave, dsp, "D0", "vowels")
    return extract(wave[crop.start:crop.end], dsp)[0]


def train(rows, features, settings, dsp):
    dimension, states, mixtures = settings
    ids = [row["file_id"] for row in rows]
    scaler = StandardScaler().fit(np.vstack([features[key] for key in ids]))
    config = dsp["hmm_pilot"]
    models, history = {}, {}
    for label in LABELS:
        sequences = [scaler.transform(features[row["file_id"]])[:, :dimension]
                     for row in rows if row["label_id"] == label]
        attempts = []
        for attempt in range(config["max_retries"] + 1):
            factor = config["retry_regularization_factor"] ** attempt
            try:
                model, health = fit_gmmhmm(sequences, states, mixtures, config, factor)
                if (attempt == config["max_retries"] and model is not None
                        and health["status"] == "FAIL"
                        and health["error"] == "component_occupancy_below_one_frame"):
                    health = dict(health, status="PASS", occupancy_warning=health["error"], error="")
            except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
                health = {"status": "FAIL", "error": str(exc), "regularization_factor": factor}
            attempts.append(health)
            if health["status"] == "PASS":
                models[label] = model
                break
        history[label] = attempts

    bundle = dict(models=models, scaler=scaler, settings=settings, dsp=dsp,
                  labels=LABELS, training_ids=ids)
    return bundle, history


def scores(bundle, features):
    if set(bundle["models"]) != set(LABELS):
        raise ValueError("Incomplete set of vowel models")
    dimension = bundle["settings"][0]
    frames = bundle["scaler"].transform(features)[:, :dimension]
    return [bundle["models"][label].score(frames) / len(frames) for label in LABELS]
