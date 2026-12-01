# XLTN cuối kỳ — Shared DSP pipeline

## Phạm vi hiện tại và entrypoints

Chủ workspace phát triển **BT1–BT2** theo [research plan](plan/BT1_BT2_RESEARCH_PLAN.md). Teammate nhận [BT3–BT4 handoff](reports/handoff/BT3_BT4_HANDOFF.md). [CONTRIBUTIONS.md](CONTRIBUTIONS.md) quy định ownership và Git workflow; [restructure report](reports/RESTRUCTURE_REPORT.md) mô tả compatibility.

- Shared Core: API `xltn.common`, canonical DSP vẫn ở các module flat `src/xltn/`; không đổi numerical convention.
- Task code: `src/xltn/bt1`, `bt2`; HMM preparation exports ở `bt3`, `bt4`.
- Config riêng: `configs/bt1`, `configs/bt2`; shared config `configs/dsp_baseline.json`.
- Run mới: `experiments/bt1/<runID>`, `experiments/bt2/<runID>`; refit mới `models/bt1`, `models/bt2`.
- Run đã PASS vẫn ở `experiments/phase02_03/v1`; task indices `experiments/bt1/historical_runs.json`, `experiments/bt2/historical_runs.json`.
- Reports mới: `reports/bt1`, `reports/bt2`; [tracker riêng](reports/bt1_bt2/CONTRIBUTION_TRACKER_BT1_BT2.md). Phase reports lịch sử giữ nguyên.

```sh
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/xltn_phase01_mpl NUMBA_CACHE_DIR=/private/tmp/xltn_numba
preflight/.venv/bin/python -m xltn.bt1.cli baseline-status
preflight/.venv/bin/python -m xltn.bt2.cli baseline-status
preflight/.venv/bin/python -m xltn.bt1.cli --help
preflight/.venv/bin/python -m xltn.bt2.cli --help
```

BT1 fit example: `python -m xltn.bt1.cli fit --config configs/bt1/fft_l2.json --output models/bt1/new_run.pkl`. BT2 fit tương tự với `configs/bt2/mfcc_combined.json`. `cv --config ... --output experiments/<task>/<fresh-run>` chỉ dùng khi thực sự cần run mới; không chạy lại baseline do đổi thư mục. `predict --model ... --manifest ... --output experiments/<task>/predictions` và `evaluate --predictions ... --output ...`. Manifest cần file_id,relative_path,speaker_id,label_id,split; split train/validation cho development, official data yêu cầu cờ `--allow-official-test` **và** xác nhận người dùng, hiện chưa được phép.

Entry `scripts/vowel_recognition.py` và toàn bộ source/artifact cũ là compatibility/reproduction; phát triển mới dùng task modules. Không cập nhật song song hai implementation. Kết quả cũ lưu provenance source cũ; module mới được kiểm tra parity riêng, không giả nhận là code đã chạy tạo checkpoint lịch sử. Không thay Git author, branch/remote hay push tự động.

Pipeline Phase 01 dùng chung cho FFT, MFCC và GMM-HMM. Dữ liệu nguyên âm đang dùng namespace `vowel_provisional`: 140 train theo quyết định người dùng; 70 official test được giữ sealed. BT4 dùng đủ 1.040 train. Không chạy chương trình gốc/audit Phase 00 lại.

## Môi trường và lệnh đã chạy

Dùng Python 3.11 và môi trường Phase 00 hiện có. Direct dependencies được pin trong `requirements.lock` / `pyproject.toml`; đây không phải lock toàn bộ dependency bắc cầu. `preflight/environment_freeze.txt` là snapshot môi trường đã dùng; clean-environment release test thuộc phase sau.

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 preflight/.venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/private/tmp/xltn_numba MPLCONFIGDIR=/private/tmp/xltn_phase01_mpl preflight/.venv/bin/python -m xltn.cli phase01 --run-id phase01_v2
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 preflight/.venv/bin/python scripts/phase01_contributions.py
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 preflight/.venv/bin/python scripts/phase01_segmentation_ablation.py
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 preflight/.venv/bin/python scripts/phase01_error_examples.py
PYTHONPATH=src preflight/.venv/bin/python scripts/build_phase01_report.py
PYTHONPATH=src preflight/.venv/bin/python scripts/verify_phase01.py
```

Các biến cache `/private/tmp` phù hợp máy chạy hiện tại, không là đường dẫn data hard-code; có thể đặt biến môi trường đến thư mục temp khác trên máy mới. Luôn chạy từ workspace root. CLI hiện có `phase01`, `validate --dataset vowels|words`, `evaluate --predictions ... --labels ... --output ...`. Chưa cung cấp `cv/fit/predict` đầy đủ BT1–BT4 ở Phase 01.

`phase01_v2` là run nghiệm thu, có cache/checkpoint và metadata. Chạy lại cùng source/config/manifest/fold hash sẽ dùng feature cache và model checkpoint; runner vẫn dựng lại review/summary, không tự train lại model PASS/FAIL đã attempt. Đổi source/config/input phải dùng run ID mới, không ghi đè bằng chứng. `phase01_v1` là attempt hạ tầng thất bại trước xử lý dữ liệu (Path truyền vào runpy); giữ log chẩn đoán trong reports. Để chỉ dựng DSP/review không pilot dùng `--skip-pilot` với một run ID mới. Các script hậu xử lý không retrain; segmentation ablation có checkpoint riêng.

## Tổ chức mã và contract

- `src/xltn/data.py`: train-only manifest/hash, TextLabels DOCX→VC code, parser có kiểm tra speaker, fixed grouped folds. Input lạ channel/sr bị từ chối trừ khi bật downmix/resample_poly rõ ràng; không tự drop.
- `dsp.py`: framing 480/160, Hamming đối xứng, STE/MA/ZCR và full magnitude FFT. Numerical core được promote từ Phase 00, đã kiểm parity qua pure functions cũ.
- `segmentation.py`: D0 nguyên trạng; D1 low-island với high-run/hysteresis/min60ms/padding; D2 chỉ dùng vowel, candidate equal-length so middle. Sample interval `[start,end)` giữ thời gian gốc; pause nội bộ không bị nối cắt.
- `features.py`: MFCC 13/26/39 qua librosa custom power spectrum và delta trước region slice, FFT full N, deterministic feature cache. Chưa có scaling/CMVN trong cache.
- `config.py`: từ chối convention không được hỗ trợ thay vì im lặng bỏ qua config. Thay đổi convention phải version.
- `evaluation.py`: prediction schema, failure denominator, unknown truth, confusion có cột FAIL, pooled OOF và fold mean ± sample SD; deterministic ranking rule.
- `acoustic.py`: limited GMMHMM adapter với temporal init, topology mask, priors/floor sau M-step, aligned LL/occupancy, stopping `map_parameter_stable` hoặc cap; không gọi MAP là ML-converged. Dùng private E/M hooks hmmlearn 0.3.3 nên pin version và có integration test.
- `visualization.py`: figure PNG/SVG dùng thời gian gốc; Before–After chung axes/thang đo, không gán heuristic thành GT.

Config khóa ở `configs/dsp_baseline.json`, candidate/status ở `configs/dsp_candidates.json`. D0 là mandatory baseline; D1/D2 chưa là winner 5-fold. Scaler chỉ fit toàn bộ frame của **fold train, chung mọi lớp**. Cache raw deterministic có thể chia giữa folds; learned scaler/models lưu theo fold/run, cùng IDs và hash.

## Bàn giao và review

Báo cáo và trạng thái được nhóm theo phase: Phase 00 canonical report/status vẫn ở `preflight/`; Phase 01 ở `reports/phase01/`. Đọc `reports/phase01/PHASE_01_REPORT.md`, `reports/phase01/phase01_status.json`, tracker dùng chung `reports/CONTRIBUTION_TRACKER.md` và quyết định tại `reports/phase01/decisions.md`. Thực nghiệm tại `experiments/phase01/phase01_v2/`: segmentation tables, cache_manifest, config/provenance, one-fold pilots, paired predictions, component ablations, figures và model health theo vòng. Bundle ở đây là fold pilot, không phải final model.

Review package là tài liệu tĩnh tại `experiments/phase01/phase01_v2/review/index.html` và `review_annotations.csv`; không có app/server/JavaScript hoặc tính năng sản phẩm. Mở tệp HTML cục bộ để nghe audio train qua relative links và xem hình; điền onset/offset theo thời gian gốc, xác nhận nhãn, reviewer và ngày trong **bản sao annotation**. Không sửa raw audio hoặc artifact Phase 00. Có 15 khó + 5 thường mỗi tập và 8 code từ trên speaker A/B (56 records tổng). Chưa có annotation thật thì không báo boundary MAE/IoU.

Không public audio, model pickle, đường dẫn speaker hoặc snapshot upstream chưa rõ license. Không load pickle không tin cậy. Pipeline không push/commit tự động. Các phase sau duy trì contribution IDs, lưu cả kết quả âm và không chọn thuật toán bằng official test.

## BT1 / BT2 provisional experiments

Use `scripts/vowel_recognition.py` with `cv`, `fit`, `predict`, or `evaluate`. Commands and contracts are in [Phase 02](reports/phase02/PHASE_02_REPORT.md) and [Phase 03](reports/phase03/PHASE_03_REPORT.md). Results use 140 provisional train files and locked speaker folds. Official test remains sealed.

## Advanced BT1–BT2 research

[Advanced results](reports/bt1_bt2/ADVANCED_RESEARCH_REPORT.md), [robustness](reports/bt1_bt2/ROBUSTNESS_REPORT.md), [acoustic errors](reports/bt1_bt2/ACOUSTIC_ERROR_ANALYSIS.md), [final candidates](reports/bt1_bt2/FINAL_CANDIDATE_COMPARISON.md). FFT-L2 unchanged; MFCC soft K4/tau10 is a provisional clean/gain candidate with white-noise trade-offs. Use `scripts/advanced_predict.py` for advanced bundles; the historical/task baseline CLIs retain their original behavior. Official test remains sealed.

`advanced_research.py initial`, `advanced`, `advanced_final_controls.py` are stage runners with immutable source/config guard and resume from PASS results. `advanced_analysis.py` selects/refits only a new provisional winner. Reporting scripts read saved results and do not train. Accepted advanced run: `experiments/bt1_bt2/advanced_v1/`. Do not rerun legacy report generators to update current research; they describe their original phase.
