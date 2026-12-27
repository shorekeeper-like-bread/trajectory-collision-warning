"""Nguồn hình: camera Wi-Fi/RTSP, webcam USB, file video. Mỗi nguồn có key, title, live, state, read(), close()."""
import logging
import threading
import time
from hashlib import sha1
from pathlib import Path
from urllib.parse import urlsplit

import cv2

from .contracts import Frame
from .settings import VIDEOS

log = logging.getLogger(__name__)

VIDEO_TYPES = (".mp4", ".avi", ".mov", ".mkv")
RETRY_S = 2.0


class FrameClock:
    """Làm mượt mốc thời gian của khung. Wi-Fi khựng 0,2 giây rồi dồn khung về một lúc, nếu lấy giờ khung đến thì
    bộ lọc tưởng vật vừa nhảy."""

    WARMUP = 20

    def __init__(self):
        self._count = 0

    def tick(self, arrival: float) -> float:
        if self._count and abs(arrival - self._t - self._period) > 1:
            self._count = 0
        if self._count <= self.WARMUP:  # đo nhịp thật của camera trước, đoán cứng 30 fps sẽ sai với máy 15 fps
            if self._count == 0:
                self._first, self._period = arrival, 1 / 30
            else:
                self._period = self._clip((arrival - self._first) / self._count)
            self._t = arrival
        else:
            expected = self._t + self._period
            error = arrival - expected
            self._t = max(expected + 0.05 * error, self._t + 0.001)
            self._period = self._clip(self._period + 0.002 * error)
        self._count += 1
        return self._t

    @staticmethod
    def _clip(period: float) -> float:
        return min(max(period, 1 / 65), 1 / 5)


class CameraGrabberThread(threading.Thread):
    """Đọc camera liên tục, chỉ giữ khung mới nhất nên hình không trễ dồn. Mất kết nối thì tự nối lại mãi."""

    live = True
    replaying = False

    def __init__(self, key: str, title: str, open_capture, problem: str):
        super().__init__(daemon=True, name="CameraGrabber")
        self.key, self.title, self.problem = key, title, problem
        self.state = "connecting"
        self._open = open_capture
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._halt = threading.Event()

    def run(self):
        seq = epoch = 0
        while not self._halt.is_set():
            cap = None
            try:
                cap = self._open()
                clock = FrameClock()
                while cap.isOpened() and not self._halt.is_set() and cap.grab():
                    t = clock.tick(time.perf_counter())
                    ok, image = cap.retrieve()
                    if not ok:
                        break
                    seq += 1
                    if self.state != "live":
                        log.info("Đã có hình từ %s (%dx%d)", self.title, image.shape[1], image.shape[0])
                    with self._cond:
                        self._latest, self.state = Frame(image, t, seq, epoch), "live"
                        self._cond.notify()
            except cv2.error:
                log.exception("Lỗi khi đọc %s", self.title)
            finally:
                if cap is not None:
                    cap.release()
            if self.state == "live" and not self._halt.is_set():
                log.warning("Mất tín hiệu từ %s, thử lại mỗi %.0f giây", self.title, RETRY_S)
            self.state = "reconnecting"
            epoch += 1
            self._halt.wait(RETRY_S)

    def read(self, timeout: float) -> Frame | None:
        with self._cond:
            self._cond.wait_for(lambda: self._latest is not None, timeout)
            frame, self._latest = self._latest, None
            return frame

    def close(self):
        self._halt.set()
        # Wi-Fi đang treo thì read() của OpenCV còn chặn tới 3 giây; luồng tự nhả camera rồi thoát, không cần đợi.
        self.join(timeout=1.0)


def url_camera(text: str) -> CameraGrabberThread:
    """Chấp nhận cả địa chỉ dán thiếu, ví dụ 192.168.1.5:8080. ValueError nếu không hiểu được."""
    text = text.strip()
    url = text if "://" in text else f"http://{text}"
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https", "rtsp") or not parts.hostname:
        raise ValueError("Địa chỉ camera phải có dạng http://192.168.1.5:8080/video hoặc rtsp://…")
    if "://" not in text and parts.port is None:
        raise ValueError("Địa chỉ thiếu số cổng. Ví dụ: 192.168.1.5:8080 (IP Webcam) hoặc 192.168.1.5:4747 (DroidCam).")
    if parts.scheme != "rtsp" and parts.path in ("", "/") and not parts.query:
        url = f"{parts.scheme}://{parts.netloc}/video"
        parts = urlsplit(url)
    # Mật khẩu có thể nằm trong user:pass@ hoặc trong ?loginpas=…, nên tên hiển thị và khoá lưu bỏ cả hai.
    host = parts.hostname + (f":{parts.port}" if parts.port else "")
    key = f"{parts.scheme}://{host}{parts.path}" + (f"#{sha1(parts.query.encode()).hexdigest()[:8]}" if parts.query else "")

    def open_capture():
        # Thiếu hai hạn chờ này thì khi Wi-Fi treo, read() chặn 30 giây.
        return cv2.VideoCapture(url, cv2.CAP_FFMPEG,
                                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])
    return CameraGrabberThread(key, f"Camera {host}", open_capture,
                               "Không kết nối được tới điện thoại. Kiểm tra: điện thoại và máy tính chung một Wi-Fi, "
                               "app đã bấm Start, địa chỉ gõ đúng.")


def _open_usb(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # camera ảo như DroidCam đăng ký qua DirectShow
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # không có MJPG thì 720p qua USB chỉ được 10 fps
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def usb_camera(index: int) -> CameraGrabberThread:
    return CameraGrabberThread(f"usb:{index}", f"Webcam số {index}", lambda: _open_usb(index),
                               f"Không mở được camera số {index}. Có thể Zoom, Zalo hoặc app khác đang dùng nó.")


def scan_cameras(busy_key: str | None) -> list[dict]:
    """Thử camera số 0 đến 5. Camera đang dùng thì bỏ qua để không cắt hình của chính nó."""
    found = []
    for index in range(6):
        if busy_key == f"usb:{index}":
            found.append({"index": index, "in_use": True})
            continue
        cap = _open_usb(index)
        try:
            ok, image = cap.read() if cap.isOpened() else (False, None)
        finally:
            cap.release()
        if ok:
            found.append({"index": index, "in_use": False, "width": image.shape[1], "height": image.shape[0]})
    return found


class PacedSource:
    """Phát theo đồng hồ của video: đúng tốc độ thật, máy chậm thì nhảy khung, tạm dừng thì đồng hồ đứng.
    Đồng hồ đếm ngược va chạm tính bằng giây thật nên không được phát chậm hay nhanh hơn."""

    live = False
    key = title = problem = ""

    def __init__(self, fps: float):
        self.fps = fps
        self.state = "live"
        self.epoch = 0
        self._index = -1      # khung vừa phát
        self._zero = None     # giờ máy ứng với khung số 0

    @property
    def replaying(self) -> bool:
        """Đang chiếu lại đoạn đã chiếu. Ghi thêm nhật ký và clip của cùng một chuyện chỉ làm đầy ổ đĩa."""
        return self.epoch > 0

    def pause(self, paused: bool):
        if self.state in ("live", "paused", "ended"):
            if self.state == "ended" and not paused:
                self.rewind()
            self.state = "paused" if paused else "live"
            self._zero = None

    def read(self, timeout: float) -> Frame | None:
        if self.state != "live":
            time.sleep(timeout)
            return None
        now = time.perf_counter()
        # Lần đầu, vừa hết tạm dừng, hoặc máy khựng cả giây: chỉnh lại đồng hồ chứ không nhảy vọt qua một đoạn.
        if self._zero is None or now - self._zero - (self._index + 1) / self.fps > 1:
            self._zero = now - (self._index + 1) / self.fps
        wait = self._zero + (self._index + 1) / self.fps - now
        if wait > 0:
            time.sleep(min(wait, timeout))
            if wait > timeout:
                return None
        target = max(self._index + 1, int((time.perf_counter() - self._zero) * self.fps))
        frame = self.frame_at(target)
        if frame is not None:
            self._index = target
        return frame

    def frame_at(self, index: int) -> Frame | None:
        raise NotImplementedError

    def rewind(self):
        raise NotImplementedError

    def close(self):
        self.state = "none"


class FileSource(PacedSource):
    problem = "Không đọc được video này. Thử file .mp4 hoặc .avi khác."

    def __init__(self, path: Path, loop: bool = True):
        self._path = path
        self._cap = self._open()
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        super().__init__(fps if 0 < fps <= 120 else 25.0)
        self.loop = loop
        self.key = f"file:{path.name}:{path.stat().st_size}"
        self.title = path.name
        self._read = 0        # số khung đã đọc trong vòng này
        self._first = 0       # chỉ số khung ứng với đầu vòng lặp hiện tại

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(str(self._path), cv2.CAP_FFMPEG)  # backend khác không mở được đường dẫn có dấu
        if not cap.isOpened():
            raise ValueError(self.problem)
        return cap

    def frame_at(self, index: int) -> Frame | None:
        image = None
        while self._first + self._read <= index:
            wanted = self._first + self._read == index
            ok, image = self._cap.read() if wanted else (self._cap.grab(), None)
            if ok:
                self._read += 1
                continue
            if not self._read:
                self.state = "error"
                return None
            if not self.loop:
                self.state = "ended"
                return None
            self.rewind()
        return Frame(image, index / self.fps, index, self.epoch)

    def rewind(self):
        """Mở lại từ đầu; tua bằng CAP_PROP_POS_FRAMES bị lệch khung với một số file. Mốc thời gian vẫn chạy tới."""
        self._first += self._read
        self._index = self._first - 1  # máy chậm có thể đã bỏ qua vài khung cuối
        self._read = 0
        self.epoch += 1
        self._cap.release()
        self._cap = self._open()

    def close(self):
        super().close()
        self._cap.release()


def list_videos() -> list[Path]:
    return sorted((p for p in VIDEOS.glob("*") if p.suffix.lower() in VIDEO_TYPES), key=lambda p: p.name.lower())


def file_video(name: str, loop: bool = True) -> FileSource:
    """Chỉ mở file đã liệt kê trong videos/, không ghép tên lạ vào đường dẫn."""
    for path in list_videos():
        if path.name == name:
            return FileSource(path, loop)
    raise ValueError("Không tìm thấy video này trong thư mục videos.")
