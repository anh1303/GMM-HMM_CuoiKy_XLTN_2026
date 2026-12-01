# BT3–BT4 handoff — preparation only

Teammate phụ trách phát triển BT3/BT4; chủ workspace chỉ làm BT1/BT2. Không có final HMM model hoặc full-grid trong hồ sơ này. Không gán tác giả cho code/pilot hiện hữu bằng phân công mới.

## Code và interface

Shared API: `xltn.common` re-export audio/manifest/folds, framing/STE/MA/ZCR, segmentation D0/D1/D2, FFT/MFCC/delta/cache, metrics/artifacts; implementation flat `src/xltn/*.py` giữ nguyên. Config `configs/dsp_baseline.json`; `configs/common/README.md` chỉ đường dẫn canonical. D2 dành vowel, word dùng full speech, không cắt middle word.

Canonical adapter: `src/xltn/acoustic.py`, `FlooredGMMHMM`, `fit_gmmhmm(sequences,states,mixtures,config,regularization_factor=1)`. Task namespaces `xltn.bt3.pilot` và `xltn.bt4.pilot` chỉ export class hiện hữu, chưa là recognizer. Runner preparation `scripts/run_phase01.py`; pilot/recovery trong preflight/scripts chỉ phục vụ reproduction. BT1/BT2 không import HMM.

Adapter pin hmmlearn0.3.3, dùng private E/M hooks: thay version phải kiểm tra tương thích. Temporal state bins→KMeans initialization; diagonal Gaussian mixtures; start0 fixed, self/next mask; một StandardScaler chung cho fold train mọi class, không fit từng class/validation. Full39D cho BT4; chọn13/26/39 là config của experiment, không tự thay contract.

## Dữ liệu, folds và môi trường

- Vowels140train/28speaker ×5labels; manifest `preflight/manifests/train_vowels.csv`, folds `proposed_vowel_folds.csv`; split provisional, test70sealed chờ GV (đề105/105).
- Words1040train/20speaker A–T ×52codes; `preflight/downloads/words/train/`, manifest `train_words.csv`, folds `proposed_word_folds.csv`; label join numeric suffix→VCxxx qua `word_labels.csv`/TextLabels.docx, không row order. VC052 “Thổ địa” có hai âm tiết. Word test chưa có.
- Một word clipping nhẹ `train_word_0691` vẫn giữ. Không loại khó/fallback. Dữ liệu/metadata speaker không public.
- Python3.11, `preflight/.venv/bin/python`, NumPy2.4.4, SciPy1.17.1, librosa0.11.0, sklearn1.8.0, hmmlearn0.3.3. Môi trường đã dùng Phase00/01; chưa khẳng định clean-machine installation.

```sh
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMBA_CACHE_DIR=/private/tmp/xltn_numba
export MPLCONFIGDIR=/private/tmp/xltn_phase01_mpl
preflight/.venv/bin/python -m xltn.cli --help
preflight/.venv/bin/python -m xltn.cli validate --dataset words
preflight/.venv/bin/python -m xltn.cli evaluate --predictions experiments/phase01/phase01_v2/pilot/vowel_provisional_D13_S3_M1_fold0/predictions.csv --labels a e i o u --output experiments/bt3/evaluation_readback
```

Lệnh evaluate trên đọc lại pilot vowel, không fit và không đọc audio. Với word, phải truyền **đủ52labels** (VC001…VC052). Đọc `xltn.data.read_word_labels` hoặc CSV để tạo danh sách. Không cần chạy lại Phase01. Lệnh lịch sử để hiểu reproduction (NOT RUN trong đợt handoff): `python -m xltn.cli phase01 --run-id <fresh-id>` sẽ chạy preparation pipeline, không phải task grid; không dùng nó để ghi đè phase01_v2. Teammate cần runner task riêng dưới bt3/bt4.

## Pilot đã đo (fold0, D0/full)

|Config|Model hợp lệ|Status|Val accuracy|Fit-only s|
|---|---:|---|---:|---:|
|Vowel D13 S3 M1|5/5|PASS|26/30 =86.67%|0.4615|
|Vowel D39 S5 M3|5/5|PASS có warnings|28/30 =93.33%|4.8849|
|Word D39 S3 M1|52/52|PASS|79/208 =37.98%|4.1636|
|Word D39 S7 M3|47/52|FAIL|Không phải accuracy recognizer hoàn chỉnh|41.8859|

Raw stress word metrics ghi0/208 vì toàn config thiếu class bị technicalFAIL; không biến47model thành accuracy52class. Failed labels VC006/011/014/036/039 sau một retry/model. Vowel heavy tất cả5chạm cap50 và support warnings; word heavy valid47 vẫn warnings (28cap/19stable). Priors/floor chống NaN không đủ dữ liệu cho components.

Chính sách: covariance floor0.001 sauMstep; prior/weight regularization, occupancy<1FAIL, support<Dwarning. Tối đa một deterministicretry regularization×10, giữS/M. `map_parameter_stable` khác pure ML convergence; dataLL có thể giảm vì MAP/floor. Không bịa MAP objective hay gọi cap50 là converged. Lịch sử initial0+updates được căn chỉnh và lưu. RSS processcumulative không phải peak riêngmodel.

Artifact canonical `experiments/phase01/phase01_v2/pilot_summary.json`, `pilot_model_health.json`, `pilot/<config>/`, `contributions/D1_validation_summary.json` và `reports/phase01/PHASE_01_REPORT.md`. D1paired nhẹ: vowel24/30 vs26, word90/208 vs79; không chọn winner từ mộtfold. Bundles là trusted local pickle, không load từ nguồn lạ.

## Reproduction và việc tiếp tục

Phase00 upstream tại `preflight/reference_code/upstream_hmm/` commitfa1eee5; nguyên bản lỗi librosa positional và dùngpriors làminit. Bản vá tối thiểu giữ riêng; patched167train/84test đạt83/84 trên upstreamdemo, **GaussianHMM**, không phải assignment GMMHMM. Không công khai upstream khôngLICENSE; không coi demo làBT3/BT4 accuracy. Labs có audio/MATLAB thiếu được ghi blocker, substitute/synthetic chỉ smoke.

Teammate: đọc MasterPlan Phase04/05, hoàn thiện task recognizer/CLI/config/grid/fivefold theo đề, chuẩn hóa scoring/length và scaler train-only; giải quyết occupancy bằng policy được công bố, giữFAIL; kiểm tra tài nguyên trước grid; đủclassmodels mới đánhgiá. Không dùng test để chọnparams. Giữ preparation kết quả và contributionC03 nguyênvẹn. Tích hợp qua shared API/configversion, review thay đổiDSP, không sửa historical caches/models. Chưa xácnhận officialsplit và Teamsinstructions; user xử lý GV. Không có yêu cầu phát triển HMM mới trong lượt tái cấu trúc.
