"""BT1: kết quả Train/Test đã lưu và nhận dạng WAV tùy chọn."""
from pathlib import Path
import os
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "xltn_matplotlib"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

# CẤU HÌNH CHẠY BT1
MODE = "compare"             # baseline / improved / compare cho WAV được chọn
AUDIO_PATH = None            # None: chỉ tổng hợp; điền WAV để nhận dạng thêm
N_FFT = 512                       # Chọn baseline cho WAV; phương án nhóm giữ cấu hình đã chốt
GAIN = 1.0
ADD_NOISE = False
SNR_DB = 10
NOISE_SEED = 42
TRUE_LABEL = None            # WAV ngoài manifest: cung cấp nhãn nếu muốn đối chiếu
SHOW_CV = False
SHOW_FIGURES = True
SHOW_INTERMEDIATE = False    # Hình từng bước bổ sung chỉ khi có AUDIO_PATH
SAVE_FIGURES = True

if __name__ == "__main__":
    from xltn.presentation.terminal import run

    run(
        "bt1", mode=MODE, audio_path=AUDIO_PATH,
        baseline_fft_nfft=N_FFT,
        gain=GAIN, add_noise=ADD_NOISE, snr_db=SNR_DB, noise_seed=NOISE_SEED,
        true_label=TRUE_LABEL, show_cv=SHOW_CV,
        show_figures=SHOW_FIGURES, show_intermediate=SHOW_INTERMEDIATE,
        save_figures=SAVE_FIGURES,
    )
