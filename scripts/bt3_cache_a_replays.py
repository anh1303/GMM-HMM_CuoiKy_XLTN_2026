"""Capture the original diagonal EM trajectory for /a/ at both BT3 settings."""
import argparse
from copy import deepcopy
from pathlib import Path
import pickle

import numpy as np

from xltn.acoustic import fit_gmmhmm
from xltn.artifacts import read_json, sha256, write_json
from xltn.bt3.cv import TRAIN
from xltn.bt3.model import sequence
from xltn.data import read_manifest

COORDINATES = [1, 2]
RUN = Path("experiments/bt3/semi_tied_full")
SETTINGS = {
    "26/4/1": (Path("models/bt3/semi_tied_full.pkl"), RUN / "fit/diagonal_history.json"),
    "26/3/3": (Path("models/bt3/semi_tied_D26_S3_M3.pkl"),
               RUN / "additional/D26_S3_M3/fit/diagonal_history.json"),
}


def capture(setting, checkpoint_path, history_path, rows):
    bundle = pickle.loads(checkpoint_path.read_bytes())
    dimension, states, mixtures = bundle["settings"]
    assert f"{dimension}/{states}/{mixtures}" == setting
    assert bundle["training_ids"] == [row["file_id"] for row in rows]
    dsp = bundle["dsp"]
    scaler = bundle["scaler"]
    views, samples = [], []
    for row in rows:
        if row["label_id"] != "a":
            continue
        x = sequence(row["relative_path"], dsp)
        indices = np.linspace(0, len(x) - 1, min(12, len(x)), dtype=int)
        samples.append(x[indices][:, COORDINATES])
        views.append(scaler.transform(x)[:, :dimension])
        for warp in dsp["training_warps"]:
            warped = sequence(row["relative_path"], dsp, warp_factor=warp)
            views.append(scaler.transform(warped)[:, :dimension])
    assert len(samples) == 28

    config = deepcopy(dsp["hmm_pilot"])
    config["capture_gaussian_parameters"] = True
    published = read_json(history_path)["a"][-1]
    _, replay = fit_gmmhmm(views, states, mixtures, config, published["regularization_factor"])
    if replay["status"] != "PASS" and replay["error"] != published.get("occupancy_warning"):
        raise RuntimeError(f"{setting}: {replay['error']}")
    np.testing.assert_allclose(
        [step["total_log_likelihood"] for step in replay["history"]],
        [step["total_log_likelihood"] for step in published["history"]],
        rtol=1e-9, atol=1e-7,
    )

    center, scale = scaler.mean_[COORDINATES], scaler.scale_[COORDINATES]
    steps = []
    for step in replay["history"]:
        means = np.asarray(step["gaussian_means"])[..., COORDINATES] * scale + center
        variances = np.asarray(step["gaussian_variances"])[..., COORDINATES] * scale**2
        steps.append(dict(iteration=step["em_updates"], ll_per_frame=step["log_likelihood_per_frame"],
                          means=means.tolist(), variances=variances.tolist(), weights=step["weights"]))
    print(f"{setting}: verified {len(steps)} snapshots", flush=True)
    return dict(settings=bundle["settings"], train_sequences=len(views),
                checkpoint_sha256=sha256(checkpoint_path), history_sha256=sha256(history_path),
                steps=steps), np.vstack(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = read_manifest(TRAIN, Path.cwd())
    assert len(rows) == 140
    replays = {}
    background = None
    for setting, (model, history) in SETTINGS.items():
        replays[setting], sample = capture(setting, model, history, rows)
        if background is None:
            background = sample
        else:
            np.testing.assert_array_equal(background, sample)
    write_json(args.output, dict(train_sha256=sha256(TRAIN), feature_coordinates=COORDINATES,
                                 background=background.tolist(), replays=replays))


if __name__ == "__main__":
    main()
