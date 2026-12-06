# Report Evidence Index

| Nội dung | Canonical path |
|---|---|
| Cấu trúc và bảo trì | `configs/vowels/README.md` |
| Active config/models | `configs/vowels/delivery_registry.json`, `models/vowels/` |
| Official predictions/metrics/native scores | `experiments/bt1_bt2/final/official/<method>/` |
| Training resubstitution predictions/metrics | `experiments/bt1_bt2/final/training/<method>/` |
| BT2 research decision and separate revised evaluation | `docs/handoff/bt2/README.md`, `experiments/bt2/targeted_refinement/` |
| BT2 Hard/K-means K2–5, Train folds và Test tách riêng | `experiments/bt2/hard_vs_kmeans_k2_k5/`, `experiments/bt2/hard_vs_kmeans_test_k2_k5/` |
| Dataset/split audit | `experiments/bt1_bt2/final/dataset_split_audit.json` |
| Fold-local OOF/checkpoints | `experiments/bt1_bt2/final/oof/<method>/` |
| Matched fixed-front controls | `experiments/bt1_bt2/final/controls/` |
| Initial Histogram MFCC evidence for BT2 audit | `experiments/bt1_bt2/final/development_prior/` |
| Boundary labels/calibration/protocol | `experiments/bt1_bt2/final/boundary/` |
| Robustness and noise metadata | `experiments/bt1_bt2/final/robustness_oof/`, `noise/` |
| Literature/source extraction | `experiments/bt1_bt2/final/literature/` |
| BT1 NFFT dimensions, prediction agreement, Euclidean ratios and L2 scope | `notebooks/01_BT1_FFT_Vowel_Recognition.ipynb`, sections 3–6; source scores/predictions in final/training and final/official |
| BT1 zero-padding and Euclidean analysis figure | `outputs/notebooks/bt1/figures/04_fft_sampling.png`, `.svg` |
| BT2 K1/K4 shared-PCA illustration and K1–5 survey | `notebooks/02_BT2_MFCC_Vowel_Recognition.ipynb`, section 4; `outputs/notebooks/bt2/figures/06_kmeans_pca_illustration.png`, `.svg` |
| Histogram reference-label scope and saved fallback counts | `experiments/bt1_bt2/final/boundary/calibration_protocol.json`; final/oof and final/official baseline diagnostics.csv; both notebooks section 1 |
| BT2 matched c0 interpretation | `experiments/bt1_bt2/final/controls/mfcc_scaled_hard_K2/summary.json`, `mfcc_suppress_c0/summary.json`; BT2 notebook section 9 |
| Figure exports | `outputs/bt1/figures/`, `outputs/bt2/figures/`, `outputs/notebooks/` |
| Verification/status | `experiments/bt1_bt2/final/verification.json`, `experiments/bt1_bt2/final/acceptance/` |
| Cleanup exact deletion list | `experiments/bt1_bt2/final/cleanup_manifest.json` |

Official results reused by default; no training/test tuning. Prediction ID and ground-truth alignment verified before aggregation.
