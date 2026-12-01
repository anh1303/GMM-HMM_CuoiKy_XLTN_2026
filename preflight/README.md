# Phase 00 artifacts

Đọc `PHASE_00_REPORT.md` trước. `phase00_status.json` là trạng thái máy đọc; `logs/*results.json` là số liệu nguồn.

Chạy từ workspace root, Python3.11. Môi trường hiện tại ở `.venv/` (system-site-packages, chỉ cài bổ sung trong venv). Lệnh có tải mạng phải được cho phép. Không chạy script demo từ upstream directory vì chương trình sẽ ghi models_train; dùng bản sao `hmm_work/`.

```sh
python3 -m venv --system-site-packages preflight/.venv
preflight/.venv/bin/python -m pip install numpy==2.4.4 scipy==1.17.1 soundfile==0.14.0 scikit-learn==1.8.0 matplotlib==3.10.8 librosa==0.11.0 hmmlearn==0.3.3
OPENBLAS_NUM_THREADS=1 preflight/.venv/bin/python preflight/scripts/audit.py
OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/private/tmp/xltn_numba preflight/.venv/bin/python preflight/scripts/reference_checks.py
OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/private/tmp/xltn_numba preflight/.venv/bin/python preflight/scripts/supplement.py
OPENBLAS_NUM_THREADS=1 NUMBA_CACHE_DIR=/private/tmp/xltn_numba preflight/.venv/bin/python preflight/scripts/word_audit.py
OPENBLAS_NUM_THREADS=1 preflight/.venv/bin/python preflight/scripts/targeted_checks.py
preflight/.venv/bin/python preflight/scripts/build_report.py
preflight/.venv/bin/python preflight/scripts/verify_artifacts.py
```

`audit.py` tạo lại manifest word rỗng trước bước word audit, nên giữ đúng thứ tự. `download_words.py` dùng listing Drive đã lưu, chỉ tải TRAIN nếu chưa có/size không khớp; không tự lấy lại listing. `prepare_hmm_patch.py` áp bản sửa vào working copy. Demo chạy từ `preflight/reference_code/hmm_work/` bằng `../../.venv/bin/python run_instrumented.py` với cùng hai biến NUMBA_CACHE_DIR/OPENBLAS_NUM_THREADS. Muốn kiểm chứng bản gốc hãy copy lại hai .py từ upstream vào một work directory mới; không ghi ngược upstream. Chi tiết lệnh đã thực thi và lỗi ở `reference_runs.md`.

Không public `downloads/`, `.venv/`, tài liệu trích đầy đủ, audio, model/pickle hoặc snapshot upstream không có license. `.gitignore` cục bộ chỉ ngăn stage nhầm; không phải giấy phép phân phối. `manifests/` giữ đường dẫn tương đối gốc phục vụ chạy lại, báo cáo chỉ dùng mã người nói ẩn danh.
