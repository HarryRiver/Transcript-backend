import os
import subprocess
import shutil
import tempfile

# Cấu hình đường dẫn FFmpeg cục bộ (portable) cho dự án
BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFMPEG_BIN_DIR = os.path.join(BACKEND_DIR, "ffmpeg", "bin")

# Thêm FFmpeg vào biến môi trường PATH của tiến trình hiện tại
if os.path.exists(FFMPEG_BIN_DIR):
    os.environ["PATH"] = FFMPEG_BIN_DIR + os.pathsep + os.environ["PATH"]

def check_ffmpeg():
    """Kiểm tra xem hệ thống có nhận diện được FFmpeg không."""
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except FileNotFoundError:
        return False

def convert_to_wav(input_path: str) -> str:
    """
    Sử dụng FFmpeg cục bộ để chuyển đổi video hoặc âm thanh bất kỳ 
    sang định dạng WAV chuẩn (16kHz, mono) tối ưu cho Faster-Whisper.
    """
    output_fd, output_path = tempfile.mkstemp(suffix=".wav")
    os.close(output_fd)  # Đóng file descriptor để FFmpeg ghi đè lên
    
    # Lệnh FFmpeg:
    # -y: tự động ghi đè
    # -i: file đầu vào
    # -ar 16000: set sample rate thành 16000Hz (chuẩn của Whisper)
    # -ac 1: set số kênh âm thanh thành 1 (mono)
    # -f wav: định dạng đầu ra wav
    cmd = [
        "ffmpeg", "-y", 
        "-i", input_path, 
        "-ar", "16000", 
        "-ac", "1", 
        output_path
    ]
    
    try:
        print(f"Running conversion: {' '.join(cmd)}")
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return output_path
    except subprocess.CalledProcessError as e:
        if os.path.exists(output_path):
            os.remove(output_path)
        raise RuntimeError(f"FFmpeg conversion failed: {e.stderr}")
