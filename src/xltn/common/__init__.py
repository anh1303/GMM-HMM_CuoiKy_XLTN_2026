"""Published Shared Core entry point; canonical implementations remain flat."""
from xltn.data import load_audio, read_manifest, load_folds, fold_records
from xltn.dsp import frames, time_features, magnitude_spectrum
from xltn.segmentation import segment, region_selection
from xltn.features import FeatureCache, extract, fft_features
from xltn.evaluation import prediction, metrics, aggregate_folds, export_evaluation
from xltn.artifacts import read_json, read_csv, write_json, write_csv, sha256, digest
