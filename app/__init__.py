import os

# OpenCV chỉ đọc hai biến này lúc được nạp, nên phải đặt trước mọi `import cv2`.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")  # UDP qua Wi-Fi hay vỡ hình
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
