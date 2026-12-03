"""BT4 acoustic frontend (D1 'words' crop -> 39-dim MFCC) and per-word left-to-right GMM-HMMs.

Reuses the shared EM training core (`xltn.acoustic.fit_gmmhmm`) without modifying BT1-BT3.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.preprocessing import StandardScaler

from xltn.acoustic import fit_gmmhmm
from xltn.data import load_audio
from xltn.features import extract
from xltn.segmentation import segment

LABELS = [f"VC{idx:03d}" for idx in range(1, 53)]
DIM = 39


def crop_wave(path, dsp):
    """Load audio and trim leading/trailing silence with detector D1 (dataset='words')."""
    wave, _, _ = load_audio(path, target_sr=dsp["audio"]["sample_rate"])
    seg, _, _ = segment(wave, dsp, "D1", "words")
    return wave[seg.start:seg.end], seg


def sequence(path, dsp):
    """Extract a (T, 39) MFCC + delta + delta-delta sequence from the D1 speech crop."""
    cropped, _ = crop_wave(path, dsp)
    features, _ = extract(cropped, dsp)
    return features


def _extract_one(args):
    path, dsp = args
    return sequence(path, dsp)


def extract_all(rows, dsp, workers=1):
    """Extract 39-dim MFCC sequences for all rows, optionally in parallel."""
    args = [(row["path"], dsp) for row in rows]
    if workers > 1:
        with ProcessPoolExecutor(workers) as executor:
            seqs = list(executor.map(_extract_one, args, chunksize=8))
    else:
        seqs = [_extract_one(item) for item in args]
    return {row["file_id"]: seq for row, seq in zip(rows, seqs)}


def _fit_label(sequences, states, mixtures, config):
    """Fit one word's GMM-HMM with regularized retry and BT3's occupancy-warning rule."""
    attempts = []
    max_retries = config["max_retries"]
    for attempt_idx in range(max_retries + 1):
        factor = config["retry_regularization_factor"] ** attempt_idx
        try:
            hmm_model, health = fit_gmmhmm(sequences, states, mixtures, config, factor)
            if (
                attempt_idx == max_retries
                and hmm_model is not None
                and health["status"] == "FAIL"
                and health["error"] == "component_occupancy_below_one_frame"
            ):
                health = dict(health, status="PASS", occupancy_warning=health["error"], error="")
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            hmm_model = None
            health = {"status": "FAIL", "error": str(exc), "regularization_factor": factor}
        attempts.append(health)
        if health["status"] == "PASS":
            return hmm_model, attempts
    return None, attempts


def _slim_attempts(attempts):
    """Keep compact log-likelihood curves for CV checkpoints while omitting large arrays."""
    slim = []
    for attempt in attempts:
        compact_history = [
            dict(
                em_updates=step["em_updates"],
                total_log_likelihood=step["total_log_likelihood"],
                log_likelihood_per_frame=step["log_likelihood_per_frame"],
            )
            for step in attempt.get("history", [])
        ]
        slim.append(dict(attempt, history=compact_history, lengths=None))
    return slim


def train(rows, features, settings, dsp, keep_history=True):
    """Fit a scaler on training frames and one GMM-HMM per word for settings=(states, mixtures)."""
    states, mixtures = settings
    training_ids = [row["file_id"] for row in rows]
    scaler = StandardScaler().fit(np.vstack([features[file_id] for file_id in training_ids]))
    config = dsp["hmm_pilot"]

    models, history = {}, {}
    for label in LABELS:
        class_sequences = [
            scaler.transform(features[row["file_id"]])[:, :DIM]
            for row in rows
            if row["label_id"] == label
        ]
        hmm_model, attempts = _fit_label(class_sequences, states, mixtures, config)
        history[label] = attempts if keep_history else _slim_attempts(attempts)
        if hmm_model is not None:
            models[label] = hmm_model

    bundle = dict(
        models=models,
        scaler=scaler,
        settings=settings,
        dsp=dsp,
        labels=LABELS,
        training_ids=training_ids,
    )
    return bundle, history


def scores(bundle, features):
    """Return frame-normalized forward log-likelihoods ordered by LABELS."""
    if set(bundle["models"]) != set(LABELS):
        raise ValueError("Incomplete set of word models")
    scaled = bundle["scaler"].transform(features)[:, :DIM]
    return [bundle["models"][label].score(scaled) / len(scaled) for label in LABELS]


def viterbi(bundle, features, label):
    """Decode the optimal Viterbi state sequence for one utterance under `label`'s HMM."""
    scaled = bundle["scaler"].transform(features)[:, :DIM]
    log_prob, state_path = bundle["models"][label].decode(scaled, algorithm="viterbi")
    return float(log_prob), np.asarray(state_path)
