"""BT4: chấm WAV bằng mô hình đã lưu và mở các hình kết quả."""
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "Data" / "Dataset_NhanDangTuRoiRac"
RESULTS = ROOT / "experiments" / "bt4"
OUTPUTS = ROOT / "outputs" / "bt4"

# CẤU HÌNH CHẠY BT4
MODEL_PATH = ROOT / "models" / "bt4" / "model.pkl"
TEST_DIR = DATASET / "test"  # Đổi "test" thành "train" để chấm lại tập Train.
LOOSE_SPEAKER = False        # True nếu tên thư mục speaker khác tiền tố tên WAV.
SHOW_FIGURES = True          # Mở các ảnh trong cửa sổ Matplotlib khi chạy xong.


def is_train_folder(folder):
    folder = Path(folder).resolve()
    train_roots = (DATASET / "train", ROOT / "preflight/downloads/words/train")
    return folder.name.casefold() == "train" or any(folder.is_relative_to(p) for p in train_roots)


def predict_folder(folder, model_path, loose_speaker=False):
    """Chạy CLI trong tiến trình riêng để backend xuất PNG không ảnh hưởng cửa sổ hiển thị."""
    folder = Path(folder).resolve()
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Không tìm thấy model: {model_path}")
    split = "train" if is_train_folder(folder) else "test"
    out = OUTPUTS / f"{split}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    command = [
        sys.executable, "-X", "utf8", "-m", "xltn.bt4.cli", "predict",
        "--model", str(Path(model_path).resolve()), "--wav-root", str(folder), "--output", str(out),
    ]
    if loose_speaker:
        command.append("--loose-speaker")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    return out


def result_summary(directory):
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    correct = sum(row[i] for i, row in enumerate(metrics["confusion_counts"]))
    accuracy = metrics["accuracy"]
    score = f"{accuracy:.2%} ({correct}/{metrics['n_labeled']} mẫu có nhãn)" if accuracy is not None else "chưa có nhãn để chấm"
    return (f"{metrics['n_samples']} WAV | Độ chính xác: {score} | "
            f"Chưa rõ nhãn: {metrics['n_unknown_truth']} | Lỗi xử lý: {metrics['failure_count']}")


def show(images):
    import matplotlib.pyplot as plt

    for title, path in images.items():
        if not path.is_file():
            print(f"Bỏ qua hình chưa có: {path.name}")
            continue
        fig, ax = plt.subplots(figsize=(12, 9), layout="constrained")
        fig.canvas.manager.set_window_title(title)
        ax.imshow(plt.imread(path))
        ax.set_title(title)
        ax.set_axis_off()
    plt.show()


def main():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "xltn_matplotlib"))
    folder = Path(TEST_DIR)
    train = is_train_folder(folder)
    label = "Train (chấm lại dữ liệu huấn luyện)" if train else "Test"
    if folder.is_dir() and any(folder.rglob("*.wav")):
        print(f"Đang nhận dạng trên {label}: {folder}", flush=True)
        directory = predict_folder(folder, MODEL_PATH, LOOSE_SPEAKER)
    else:
        print(f"Chưa có WAV trong thư mục {'Train' if train else 'Test'}")
        directory = None

    cv_dir = RESULTS / "cv_verified"
    if (cv_dir / "summary.csv").is_file():
        with (cv_dir / "summary.csv").open(encoding="utf-8", newline="") as stream:
            print("\nCV theo người nói   nStates   nMixes   Accuracy")
            for row in csv.DictReader(stream):
                print(f"                   {row['states']:>6}   {row['mixtures']:>6}   {float(row['accuracy_pct']):6.2f}%")
    if (cv_dir / "selection.json").is_file():
        winner = json.loads((cv_dir / "selection.json").read_text(encoding="utf-8"))["winner"]
        print(f"CV chọn {winner['states']} trạng thái, {winner['mixtures']} Gaussian/trạng thái.")

    if directory is not None:
        print(f"\n{label} | {result_summary(directory)}\nKết quả: {directory}")
    if SHOW_FIGURES:
        images = {
            "CV · Độ chính xác theo số trạng thái và số Gaussian": cv_dir / "accuracy_grid.png",
            "Train · Hội tụ EM": RESULTS / "fit_verified/em_selected.png",
        }
        if directory is not None:
            images[f"{label} · Ma trận nhầm lẫn"] = directory / "confusion.png"
            images[f"{label} · Chuỗi trạng thái Viterbi"] = directory / "viterbi_paths.png"
        show(images)


if __name__ == "__main__":
    main()
