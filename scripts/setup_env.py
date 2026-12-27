"""Cài đặt một lần: chọn PyTorch theo GPU, cài thư viện, tải mô hình, tự kiểm tra. Chạy qua setup.bat.

Chỉ dùng thư viện chuẩn vì lúc này chưa cài gì. Chạy lại bao nhiêu lần cũng được, bước đã xong sẽ bỏ qua.
"""
import hashlib
import shutil
import subprocess
import sys
import urllib.request
import winreg
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
PY = VENV / "Scripts" / "python.exe"
NO_GPU = VENV / "gpu_khong_dung_duoc.txt"
TORCH, TORCHVISION = "2.11.0", "0.26.0"
WEIGHTS = ROOT / "models" / "yolo11s.pt"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt"
# File .pt là pickle, nạp file bị đánh tráo là chạy mã lạ, nên phải khớp mã băm GitHub công bố.
WEIGHTS_SHA256 = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"

# torch.cuda.is_available() vẫn True khi GPU không được bản torch này hỗ trợ, nên phải tính thật.
GPU_CHECK = """
import torch, torchvision
x = torch.rand(1, 3, 64, 64, device="cuda").half()
torch.nn.Conv2d(3, 8, 3).cuda().half()(x).sum().item()
box = torch.tensor([[0., 0., 9., 9.], [1., 1., 9., 9.]], device="cuda")
assert torchvision.ops.nms(box, torch.tensor([.9, .8], device="cuda"), .5).numel() == 1
print("   GPU tính được:", torch.cuda.get_device_name(0))
"""

SELF_CHECK = """
import numpy as np, imageio_ffmpeg
from app.detector import Detector
det = Detector()
det.warmup((720, 1280))
print(f"   Nhận diện chạy trên {det.device_name}, ảnh {det.imgsz} px, {det.infer_ms:.0f} ms mỗi khung")
imageio_ffmpeg.get_ffmpeg_exe()
"""


def stop(message: str):
    print("\nCHƯA CÀI XONG. " + message)
    sys.exit(1)


def venv_python(*args, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run([str(PY), "-X", "utf8", *map(str, args)], cwd=ROOT, **kwargs)


def pip_install(*args):
    if venv_python("-m", "pip", "install", "--disable-pip-version-check", *args).returncode:
        stop("Tải hoặc cài thư viện bị lỗi (xem dòng đỏ phía trên). Kiểm tra mạng và ổ đĩa rồi chạy lại setup.bat.")


def check_path_length():
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            long_paths = winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1
    except OSError:
        long_paths = False
    if len(str(ROOT)) > 100 and not long_paths:
        stop(f"Đường dẫn thư mục dài {len(str(ROOT))} ký tự, Windows sẽ không giải nén được PyTorch. "
             "Hãy dời cả thư mục ra chỗ ngắn hơn, ví dụ C:\\radar, rồi chạy lại.")


def pick_variant() -> tuple[str, str]:
    if NO_GPU.exists():
        return "cpu", "GPU đã thử và không tính được. Muốn thử lại thì xoá thư mục .venv rồi chạy setup.bat"
    smi = shutil.which("nvidia-smi")
    if not smi:
        return "cpu", "không thấy GPU NVIDIA"
    out = subprocess.run([smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=30).stdout
    caps = [float(line) for line in out.split() if line.replace(".", "", 1).isdigit()]
    if not caps:
        return "cpu", "driver NVIDIA quá cũ nên không đọc được đời GPU. Cập nhật driver rồi chạy lại để dùng GPU"
    if max(caps) < 5.0:
        return "cpu", f"GPU NVIDIA đời quá cũ (compute {max(caps)})"
    return ("cu128" if max(caps) >= 7.5 else "cu126"), f"GPU NVIDIA, compute {max(caps)}"


def installed_torch() -> str:
    code = "import importlib.metadata as m; print(m.version('torch'), m.version('torchvision'))"
    return venv_python("-c", code, capture_output=True, text=True).stdout.strip()


def install_torch(variant: str):
    if installed_torch() == f"{TORCH}+{variant} {TORCHVISION}+{variant}":
        print("   Đã cài từ trước.")
        return
    pip_install(f"torch=={TORCH}+{variant}", f"torchvision=={TORCHVISION}+{variant}",
                "--index-url", f"https://download.pytorch.org/whl/{variant}")


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download_weights():
    if WEIGHTS.exists() and sha256(WEIGHTS) == WEIGHTS_SHA256:
        print("   Đã tải từ trước.")
        return
    WEIGHTS.parent.mkdir(exist_ok=True)
    part = WEIGHTS.with_suffix(".part")
    try:
        with urllib.request.urlopen(WEIGHTS_URL, timeout=60) as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    except OSError as e:
        stop(f"Không tải được mô hình yolo11s.pt ({e}). Kiểm tra mạng rồi chạy lại setup.bat.")
    if sha256(part) != WEIGHTS_SHA256:
        part.unlink()
        stop("File yolo11s.pt tải về không khớp mã kiểm tra. Chạy lại setup.bat để tải lại.")
    part.replace(WEIGHTS)


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    print("CÀI ĐẶT PHẦN MỀM CẢNH BÁO VA CHẠM SỚM\n")
    check_path_length()

    print("[1/6] Tạo môi trường Python riêng (.venv)")
    if not PY.exists() or venv_python("-c", "import pip", capture_output=True).returncode:
        if subprocess.run([sys.executable, "-m", "venv", "--clear", str(VENV)]).returncode:
            stop("Không tạo được .venv. Kiểm tra quyền ghi vào thư mục này.")

    variant, why = pick_variant()
    size = "0,3 GB" if variant == "cpu" else "3 GB"
    print(f"[2/6] Cài PyTorch bản {variant} ({why}). Tổng dung lượng tải khoảng {size}, có thể mất vài phút đến vài chục phút.")
    install_torch(variant)

    if variant != "cpu":
        print("[3/6] Thử tính trên GPU")
        if venv_python("-c", GPU_CHECK).returncode:
            print("   GPU này không chạy được với PyTorch. Chuyển sang bản CPU, phần mềm vẫn dùng được nhưng chậm hơn.")
            NO_GPU.write_text(why, encoding="utf-8")
            install_torch("cpu")
    else:
        print("[3/6] Bỏ qua phần thử GPU")

    print("[4/6] Cài các thư viện còn lại")
    pip_install("-r", ROOT / "requirements.txt")

    print("[5/6] Tải mô hình nhận diện yolo11s.pt (18 MB)")
    download_weights()

    print("[6/6] Tự kiểm tra")
    if venv_python("-c", SELF_CHECK).returncode:
        stop("Phần nhận diện không chạy được. Chụp lại màn hình này để nhờ hỗ trợ.")
    if venv_python("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_ground.py", "tests/test_motion.py",
                   "tests/test_risk.py").returncode:
        stop("Bộ kiểm thử không đạt. Chụp lại màn hình này để nhờ hỗ trợ.")

    print("\nCÀI ĐẶT XONG. Bấm đúp run.bat để chạy.")


if __name__ == "__main__":
    main()
