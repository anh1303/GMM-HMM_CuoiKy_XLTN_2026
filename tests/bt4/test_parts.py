"""Unit tests for BT4 data layer, D1 silence trimming, 39-dim MFCC, single-word EM, and Viterbi."""
import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from xltn.acoustic import fit_gmmhmm
from xltn.artifacts import read_json
from xltn.bt4 import data, model
from xltn.data import load_audio

DSP = read_json("configs/dsp_baseline.json")
TRAIN_DIR = data.TRAIN_ROOT / "train"


@pytest.fixture(scope="module")
def rows():
    labels = data.load_labels()
    return data.validate_train(data.build_rows(TRAIN_DIR, labels), labels)


def test_data_layer(rows):
    assert len(rows) == 1040
    assert len({row["speaker_id"] for row in rows}) == 20
    assert len({row["label_id"] for row in rows}) == 52
    for fold in range(5):
        train_rows, val_rows = data.split_fold(rows, fold)
        assert len({row["speaker_id"] for row in val_rows}) == 4 and len(val_rows) == 208
        assert not ({row["speaker_id"] for row in train_rows} & {row["speaker_id"] for row in val_rows})


def test_d1_crop_and_mfcc_multiple_files(rows):
    sample_rows = [rows[idx * 53 % len(rows)] for idx in range(20)]
    strictly_trimmed = 0
    for row in sample_rows:
        raw, sample_rate, _ = load_audio(row["path"], target_sr=DSP["audio"]["sample_rate"])
        cropped, seg = model.crop_wave(row["path"], DSP)
        assert 0 <= seg.start < seg.end <= len(raw)
        assert len(cropped) == seg.end - seg.start
        assert len(cropped) >= int(sample_rate * 0.06)
        if len(cropped) < len(raw):
            strictly_trimmed += 1
        feats = model.sequence(row["path"], DSP)
        assert feats.shape[1] == 39 and np.isfinite(feats).all() and len(feats) >= 10
    assert strictly_trimmed >= 18


def test_em_same_word_multi_speaker_and_viterbi(rows):
    same_word = [row for row in rows if row["label_id"] == "VC001"][:6]
    assert len(same_word) == 6
    assert len({row["speaker_id"] for row in same_word}) == 6
    assert {row["label_id"] for row in same_word} == {"VC001"}

    feats = model.extract_all(same_word, DSP)
    scaler = StandardScaler().fit(np.vstack([feats[row["file_id"]] for row in same_word]))
    seqs = [scaler.transform(feats[row["file_id"]])[:, : model.DIM] for row in same_word]

    hmm_model, health = fit_gmmhmm(seqs, states=4, mixtures=2, config=DSP["hmm_pilot"])
    assert health["status"] == "PASS"
    ll_values = [step["total_log_likelihood"] for step in health["history"]]
    assert len(ll_values) >= 2
    assert ll_values[-1] > ll_values[0]
    assert all(curr >= prev - 1e-3 * abs(prev) - 1e-6 for prev, curr in zip(ll_values, ll_values[1:]))

    log_prob, state_path = hmm_model.decode(seqs[0], algorithm="viterbi")
    assert np.isfinite(log_prob)
    assert len(state_path) == len(seqs[0])
    assert state_path[0] == 0 and np.all(np.diff(state_path) >= 0) and np.all(np.diff(state_path) <= 1)
