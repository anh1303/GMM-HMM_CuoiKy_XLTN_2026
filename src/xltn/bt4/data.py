"""BT4 dataset loading, train integrity checks, and speaker-disjoint folds."""
from collections import Counter
from pathlib import Path

from xltn.data import parse_word_filename, read_word_labels

TRAIN_ROOT = Path("Data/Dataset_NhanDangTuRoiRac")
# Five speaker-disjoint folds (4 speakers each), matching preflight/manifests/proposed_word_folds.csv.
FOLD_SPEAKERS = [list("EJOT"), list("FKPS"), list("BGLQ"), list("CHMR"), list("ADIN")]
FOLD_OF = {speaker: fold for fold, speakers in enumerate(FOLD_SPEAKERS) for speaker in speakers}
EXPECTED_SPEAKERS = sorted(FOLD_OF)


def load_labels(root=TRAIN_ROOT):
    """Return {label_id: word_text} (VC001..VC052) from TextLabels.docx."""
    return read_word_labels(Path(root) / "TextLabels.docx")


def _list_wav_files(wav_root):
    paths = sorted(Path(wav_root).rglob("*.wav"))
    if not paths:
        raise ValueError(f"No .wav files found under {wav_root}")
    return paths


def build_rows(wav_root, label_map, strict_speaker=True):
    """Strict loader for training/CV: every WAV must match <speaker>/<X##>.wav."""
    rows = []
    for path in _list_wav_files(wav_root):
        speaker, code, raw = parse_word_filename(path, label_map, strict_speaker)
        rows.append(
            dict(
                file_id=path.stem,
                path=str(path),
                speaker_id=speaker,
                label_id=code,
                label_raw=raw,
            )
        )
    if len({row["file_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate file IDs")
    return rows


def build_predict_rows(wav_root, label_map, strict_speaker=True):
    """Resilient loader for prediction: separates filename errors from WAV content errors.

    Files with unrecognized names keep `label_id=""` (unknown truth) so valid labeled files
    still produce accurate metrics and confusion matrices without guessed labels.
    """
    root = Path(wav_root).resolve()
    paths = _list_wav_files(root)
    stem_counts = Counter(path.stem for path in paths)

    rows, unrecognized = [], []
    for path in paths:
        rel_path = path.relative_to(root).as_posix()
        file_id = path.stem if stem_counts[path.stem] == 1 else path.relative_to(root).with_suffix("").as_posix()
        try:
            speaker, code, raw = parse_word_filename(path, label_map, strict_speaker)
            rows.append(
                dict(
                    file_id=file_id,
                    path=str(path),
                    relative_path=rel_path,
                    speaker_id=speaker,
                    label_id=code,
                    label_raw=raw,
                    filename_error="",
                )
            )
        except ValueError as exc:
            speaker = path.parent.name if path.parent != root else "UNKNOWN"
            row = dict(
                file_id=file_id,
                path=str(path),
                relative_path=rel_path,
                speaker_id=speaker,
                label_id="",
                label_raw="",
                filename_error=str(exc),
            )
            rows.append(row)
            unrecognized.append(row)
    return rows, unrecognized


def validate_train(rows, label_map, expected_speakers=EXPECTED_SPEAKERS):
    """Fail fast if training data is missing speakers, labels, files, or (speaker, word) pairs."""
    expected_labels = sorted(label_map)
    expected_total = len(expected_speakers) * len(expected_labels)
    speakers = sorted({row["speaker_id"] for row in rows})
    if speakers != sorted(expected_speakers):
        missing_speakers = sorted(set(expected_speakers) - set(speakers))
        extra_speakers = sorted(set(speakers) - set(expected_speakers))
        raise ValueError(f"Training speaker mismatch: missing={missing_speakers}, extra={extra_speakers}")

    pair_counts = Counter((row["speaker_id"], row["label_id"]) for row in rows)
    duplicates = sorted(pair for pair, count in pair_counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate (speaker, label) pairs in training set: {duplicates[:5]}")

    expected_pairs = {(speaker, label) for speaker in expected_speakers for label in expected_labels}
    missing_pairs = sorted(expected_pairs - set(pair_counts))
    if missing_pairs:
        raise ValueError(f"Missing {len(missing_pairs)} (speaker, label) pairs in training set, e.g. {missing_pairs[:5]}")

    if len(rows) != expected_total:
        raise ValueError(f"Expected {expected_total} training files, found {len(rows)}")

    missing_files = [row["path"] for row in rows if not Path(row["path"]).is_file()]
    if missing_files:
        raise ValueError(f"Missing audio files: {missing_files[:5]}")
    return rows


def warn_dataset(rows, label_map):
    """Non-blocking integrity summary for test/evaluation directories."""
    warnings = []
    unrecognized = [row for row in rows if not row.get("label_id")]
    labeled = [row for row in rows if row.get("label_id")]
    if unrecognized:
        sample_ids = [row["file_id"] for row in unrecognized[:5]]
        warnings.append(
            f"{len(unrecognized)} file(s) had unrecognized filenames (truth left empty, excluded from accuracy): {sample_ids}"
        )
    if not labeled:
        return warnings

    expected_labels = set(label_map)
    by_speaker = {}
    for row in labeled:
        by_speaker.setdefault(row["speaker_id"], []).append(row["label_id"])

    for speaker, codes in sorted(by_speaker.items()):
        counts = Counter(codes)
        duplicates = sorted(code for code, count in counts.items() if count > 1)
        missing = sorted(expected_labels - set(counts))
        if duplicates:
            warnings.append(f"Speaker {speaker}: duplicate labels {duplicates[:5]}")
        if missing:
            warnings.append(f"Speaker {speaker}: missing {len(missing)}/{len(expected_labels)} labels (e.g. {missing[:5]})")

    uncovered = sorted(expected_labels - {row["label_id"] for row in labeled})
    if uncovered:
        warnings.append(f"Dataset missing {len(uncovered)} labels overall (e.g. {uncovered[:5]})")
    return warnings


def split_fold(rows, fold):
    """Split rows into speaker-disjoint (train_rows, val_rows) for the requested fold index."""
    if not 0 <= fold < len(FOLD_SPEAKERS):
        raise ValueError(f"Fold index must be in 0..{len(FOLD_SPEAKERS) - 1}, got {fold!r}")
    train_rows = [row for row in rows if FOLD_OF[row["speaker_id"]] != fold]
    val_rows = [row for row in rows if FOLD_OF[row["speaker_id"]] == fold]
    if {row["speaker_id"] for row in train_rows} & {row["speaker_id"] for row in val_rows}:
        raise ValueError("Speaker leakage")
    return train_rows, val_rows
