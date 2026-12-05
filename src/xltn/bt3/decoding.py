"""Endpoint-constrained decoding using the same log-space kernels as hmmlearn 0.3.3."""
import numpy as np
from hmmlearn import _hmmc

from .model import LABELS


def final_log_likelihood(model, frames):
    emissions = model._compute_log_likelihood(frames)
    _, forward = _hmmc.forward_log(model.startprob_, model.transmat_, emissions)
    return forward[-1, -1]


def final_scores(bundle, features):
    frames = bundle["scaler"].transform(features)[:, :bundle["settings"][0]]
    return [final_log_likelihood(bundle["models"][label], frames) / len(frames)
            for label in LABELS]


def final_viterbi(model, frames):
    emissions = model._compute_log_likelihood(frames)
    # Make paths that end in another state impossible, then backtrack normally.
    emissions[-1, :-1] = -np.inf
    score, path = _hmmc.viterbi(model.startprob_, model.transmat_, emissions)
    if not np.isfinite(score):
        raise ValueError("No finite Viterbi path reaches the final state")
    return score, path
