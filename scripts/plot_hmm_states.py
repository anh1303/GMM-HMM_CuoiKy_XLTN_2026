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
from xltn.data import load_audio
from xltn.features import extract
from xltn.segmentation import segment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "manifest", "predictions", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--task", choices=["bt3", "bt4"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with args.model.open("rb") as stream:
        bundle = pickle.load(stream)
    if "dsp" in bundle:
        dsp, labels, dim = bundle["dsp"], bundle["labels"], bundle["settings"][0]
    else:  # A's Phase 01 pilot bundle
        dsp, labels, dim = bundle["config"], bundle["label_order"], bundle["dimension"]
    if set(labels) != set(bundle["models"]) or len(labels) != (5 if args.task=="bt3" else 52):
        raise ValueError("Expected one trained model per class")
    rows = read_csv(args.manifest)
    logged = {r["file_id"]:r for r in read_csv(args.predictions)}
    metadata = args.predictions.with_name("decoding.json")
    final_state = read_json(metadata)["final_state"] if metadata.is_file() else bundle.get("final_state", False)
    if len(rows) != len(logged) or {r["file_id"] for r in rows} != set(logged):
        raise ValueError("Manifest and prediction IDs must match")
    chosen = random.Random(args.seed).sample(sorted(rows, key=lambda r:r["file_id"]), 5)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/"selection.json", dict(seed=args.seed, model=str(args.model),
               manifest=str(args.manifest), predictions=str(args.predictions), final_state=final_state,
               ids=[r["file_id"] for r in chosen]))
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
    for row, axes in zip(chosen, panels):
        path = Path(row["relative_path"])
        wave, sr, _ = load_audio(path)
        crop, _, _ = segment(wave, dsp, "D0", "vowels" if args.task=="bt3" else "words")
        features, starts = extract(wave[crop.start:crop.end], dsp)
        frames = bundle["scaler"].transform(features)[:, :dim]
        models = bundle["models"]
        if final_state:
            scores = [final_log_likelihood(models[label], frames)/len(frames) for label in labels]
        else:
            scores = [models[label].score(frames)/len(frames) for label in labels]
        winner = labels[np.argmax(scores)]
        saved = logged[row["file_id"]]
        if winner != saved["pred_label_id"] or row["label_id"] != saved["true_label_id"]:
            raise ValueError(f"Prediction mismatch for {path}")
        np.testing.assert_allclose(max(scores), float(saved["score_top1"]), rtol=1e-8)
        if final_state:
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
        title = f"{path.parent.name}/{path.name}   ·   true /{row['label_id']}/   ·   predicted /{winner}/"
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
        fig.savefig(args.output/(row["file_id"]+".png"),dpi=160)
        plt.close(fig)
    overview.savefig(args.output/"five_paths.png",dpi=150)
    plt.close(overview)
    write_csv(args.output/"states.csv", paths)


if __name__=="__main__":
    main()
