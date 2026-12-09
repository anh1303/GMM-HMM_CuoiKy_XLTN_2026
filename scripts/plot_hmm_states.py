"""Plot five reproducibly sampled recordings and their winning HMM's state path."""
import argparse
from pathlib import Path
import pickle
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from xltn.artifacts import read_csv, read_json, write_csv, write_json
from xltn.bt3.decoding import final_log_likelihood, final_viterbi
from xltn.bt4 import model as bt4_model
from xltn.data import load_audio
from xltn.features import extract
from xltn.segmentation import segment


def _load_bt4_bundle(bundle):
    dsp = bundle["dsp"]
    labels = list(bundle["labels"])
    settings = bundle["settings"]
    if len(settings) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in settings):
        raise ValueError(f"BT4 settings must be (states, mixtures), got {settings!r}")
    states, mixtures = settings
    dim = bt4_model.DIM
    scaler_dim = getattr(bundle.get("scaler"), "n_features_in_", None)
    if scaler_dim != dim:
        raise ValueError(f"BT4 scaler expects {scaler_dim} features, required {dim}")
    if labels != list(bt4_model.LABELS) or set(bundle["models"]) != set(bt4_model.LABELS):
        raise ValueError("BT4 bundle labels/models must match the 52 canonical word classes in order")
    for label in bt4_model.LABELS:
        hmm_model = bundle["models"][label]
        if hmm_model.n_components != states or hmm_model.n_mix != mixtures or hmm_model.means_.shape[-1] != dim:
            raise ValueError(
                f"BT4 model {label} mismatch: expected ({states} states, {mixtures} mixes, {dim} dims)"
            )
    return dsp, labels, dim


def _resolve_audio_path(row, task, wav_root):
    if task == "bt4" and row.get("path"):
        candidate = Path(row["path"])
    else:
        raw = row.get("relative_path") or row.get("path")
        if not raw:
            raise ValueError(f"Manifest row {row.get('file_id')!r} is missing both 'path' and 'relative_path'")
        candidate = Path(raw)
        if not candidate.is_absolute() and wav_root is not None:
            candidate = wav_root / candidate
    if not candidate.is_file():
        hint = "" if wav_root is not None else " (pass --wav-root or include 'path' in manifest)"
        raise FileNotFoundError(f"Audio file not found for {row.get('file_id')!r}: {candidate}{hint}")
    return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "manifest", "predictions", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--task", choices=["bt3", "bt4"], required=True)
    parser.add_argument("--wav-root", type=Path, default=None,
                        help="Root directory used to resolve relative_path entries when 'path' is absent")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with args.model.open("rb") as stream:
        bundle = pickle.load(stream)
    if args.task == "bt4":
        dsp, labels, dim = _load_bt4_bundle(bundle)
    else:
        if "dsp" in bundle:
            dsp, labels, dim = bundle["dsp"], bundle["labels"], bundle["settings"][0]
        else:  # Legacy checkpoint schema.
            dsp, labels, dim = bundle["config"], bundle["label_order"], bundle["dimension"]
        if set(labels) != set(bundle["models"]) or len(labels) != 5:
            raise ValueError("Expected one trained model per class")
    rows = read_csv(args.manifest)
    logged = {r["file_id"]:r for r in read_csv(args.predictions)}
    metadata = args.predictions.with_name("decoding.json")
    final_state = read_json(metadata)["final_state"] if metadata.is_file() else bundle.get("final_state", False)
    if args.task == "bt4" and final_state:
        raise ValueError("BT4 does not support final_state decoding")
    if len(rows) != len(logged) or {r["file_id"] for r in rows} != set(logged):
        raise ValueError("Manifest and prediction IDs must match")
    eligible = [r for r in rows if logged[r["file_id"]].get("status", "PASS") == "PASS"] if args.task == "bt4" else rows
    if len(eligible) < 5:
        raise ValueError(f"Expected at least 5 PASS recordings to plot, got {len(eligible)}")
    chosen = random.Random(args.seed).sample(sorted(eligible, key=lambda r:r["file_id"]), 5)
    resolved_paths = [_resolve_audio_path(row, args.task, args.wav_root) for row in chosen]
    args.output.mkdir(parents=True, exist_ok=False)
    selection_payload = dict(seed=args.seed, model=str(args.model),
                             manifest=str(args.manifest), predictions=str(args.predictions),
                             final_state=final_state, ids=[r["file_id"] for r in chosen])
    if args.task == "bt4":
        selection_payload["images"] = [
            dict(file_id=r["file_id"], image=f"sample_{idx:02d}.png")
            for idx, r in enumerate(chosen, 1)
        ]
    write_json(args.output/"selection.json", selection_payload)
    overview = plt.figure(figsize=(13, 10), layout="constrained")
    grid = overview.add_gridspec(3, 2)
    panels = []
    for index in range(5):
        pair = grid[index//2, index%2].subgridspec(2, 1, hspace=0)
        top = overview.add_subplot(pair[0])
        bottom = overview.add_subplot(pair[1], sharex=top)
        top.tick_params(labelbottom=False)
        panels.append((top, bottom))
    paths = []
    for idx, (row, path, axes) in enumerate(zip(chosen, resolved_paths, panels), 1):
        models = bundle["models"]
        if args.task == "bt4":
            wave, sr, _ = load_audio(path, target_sr=dsp["audio"]["sample_rate"])
            cropped, crop = bt4_model.crop_wave(path, dsp)
            features, starts = extract(cropped, dsp)
            scores = bt4_model.scores(bundle, features)
            winner = labels[int(np.argmax(scores))]
        else:
            wave, sr, _ = load_audio(path)
            crop, _, _ = segment(wave, dsp, "D0", "vowels")
            features, starts = extract(wave[crop.start:crop.end], dsp)
            frames = bundle["scaler"].transform(features)[:, :dim]
            if final_state:
                scores = [final_log_likelihood(models[label], frames)/len(frames) for label in labels]
            else:
                scores = [models[label].score(frames)/len(frames) for label in labels]
            winner = labels[np.argmax(scores)]
        saved = logged[row["file_id"]]
        if winner != saved["pred_label_id"] or row["label_id"] != saved["true_label_id"]:
            raise ValueError(f"Prediction mismatch for {path}")
        np.testing.assert_allclose(max(scores), float(saved["score_top1"]), rtol=1e-8)
        if args.task == "bt4":
            _, states = bt4_model.viterbi(bundle, features, winner)
        elif final_state:
            _, states = final_viterbi(models[winner], frames)
        else:
            _, states = models[winner].decode(frames, algorithm="viterbi")
        length = round(sr*dsp["framing"]["frame_ms"]/1000)
        left = starts + crop.start
        right = np.minimum(left+length, crop.end)
        centers = (left+right)/(2*sr)
        edges = np.r_[left[0]/sr, (centers[:-1]+centers[1:])/2, right[-1]/sr]
        for i, state in enumerate(states):
            paths.append(dict(file_id=row["file_id"], filename=str(path), truth=row["label_id"],
                              predicted=winner, frame=i, center_s=centers[i], state=int(state)+1))
        display_name = row["file_id"] if args.task == "bt4" else f"{path.parent.name}/{path.name}"
        title = f"{display_name}   ·   true /{row['label_id']}/   ·   predicted /{winner}/"
        if final_state:
            title += f"   ·   required end S{models[winner].n_components}"
        fig, detail = plt.subplots(2, 1, sharex=True, figsize=(9, 4.3), layout="constrained")
        for top, bottom in (detail, axes):
            top.plot(np.arange(len(wave))/sr, wave, lw=.5, color="#315b74")
            top.axvspan(crop.start/sr, crop.end/sr, color="#589bb0", alpha=.13)
            top.set(title=title, ylabel="Amplitude")
            bottom.stairs(states+1, edges, baseline=None, lw=2, color="#ac4e28")
            n = models[winner].n_components
            bottom.set(yticks=range(1,n+1), ylim=(.6,n+.4), ylabel="HMM state",
                       xlabel="Time in original recording (s)")
            for ax in (top,bottom):
                ax.set_xlim(0,len(wave)/sr)
        out_name = f"sample_{idx:02d}.png" if args.task == "bt4" else row["file_id"] + ".png"
        fig.savefig(args.output/out_name, dpi=160)
        plt.close(fig)
    overview.savefig(args.output/"five_paths.png",dpi=150)
    plt.close(overview)
    write_csv(args.output/"states.csv", paths)


if __name__=="__main__":
    main()
