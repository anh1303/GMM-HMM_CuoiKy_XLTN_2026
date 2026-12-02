"""BT1: nhận dạng nguyên âm bằng FFT và so sánh kết quả theo yêu cầu đề."""
from pathlib import Path
import sys,os,tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'xltn_matplotlib'))
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))

# CẤU HÌNH CHẠY BT1
MODE = "compare"             # baseline / improved / compare
AUDIO_PATH = None            # Điền đường dẫn WAV; None chọn một file minh họa
N_FFT = 512                      # chỉ thay baseline; final giữ spec đã khóa
GAIN = 1.0
ADD_NOISE = False
SNR_DB = 10
NOISE_SEED = 42
TRUE_LABEL = None            # WAV ngoài manifest: không đoán nhãn từ tên file
RESULT_SET = "official"      # official / development
SHOW_FIGURES = True
SHOW_INTERMEDIATE = False    # Cửa sổ tổng hợp gồm sáu hình cần thiết
SHOW_ALL_FILES = True
SAVE_FIGURES = True

if __name__ == "__main__":
    from xltn.presentation.terminal import run
    run("bt1",mode=MODE,audio_path=AUDIO_PATH,baseline_fft_nfft=N_FFT,gain=GAIN,
        add_noise=ADD_NOISE,snr_db=SNR_DB,noise_seed=NOISE_SEED,true_label=TRUE_LABEL,
        result_set=RESULT_SET,show_figures=SHOW_FIGURES,show_intermediate=SHOW_INTERMEDIATE,
        show_all_files=SHOW_ALL_FILES,save_figures=SAVE_FIGURES)
