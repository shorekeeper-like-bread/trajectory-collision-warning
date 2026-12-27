"""YOLO11 + ByteTrack, và luật nhận ra người đang lái xe hoặc đồ đang cầm trên tay."""
import logging
import os
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

from .contracts import Detection
from .settings import CLASSES, CONFIG, ROOT

log = logging.getLogger(__name__)

# Đặt trước khi import để không đụng vào cài đặt Ultralytics dùng chung của máy.
os.environ["YOLO_CONFIG_DIR"] = str(CONFIG / "ultralytics")
os.environ["YOLO_OFFLINE"] = "true"  # mọi thứ đã cài sẵn, thư viện không có lý do gì để dò mạng
(CONFIG / "ultralytics").mkdir(parents=True, exist_ok=True)

import torch  # noqa: E402
from ultralytics import YOLO, settings as yolo_settings  # noqa: E402
from ultralytics.utils.events import events  # noqa: E402

yolo_settings.update({"sync": False})  # mặc định thư viện gửi thống kê sử dụng về máy chủ của họ
events.enabled = False

EDGE_PX = 3              # đáy hộp sát mép dưới khung: chân nằm ngoài hình
RIDER_OVERLAP = 0.5
HELD_LIFT = 0.08         # đáy đồ vật cao hơn chân người chừng này (phần chiều cao người) là đang được cầm
HELD_AFTER_S = 0.5
SLOW_GPU_MS = 25
WARMUP_S = 3.0           # GPU đang nghẽn thì mỗi lần thử mất vài giây, thử mãi là bỏ trống camera ngần ấy lâu
GPU_SIZE = 960           # giúp thấy chai, bóng ở xa mà trên GPU chỉ chậm thêm khoảng 2 ms


class Detector:
    def __init__(self, weights: str = "models/yolo11s.pt"):
        path = Path(weights) if Path(weights).is_absolute() else ROOT / weights
        if not path.exists():
            raise FileNotFoundError(f"Thiếu mô hình nhận diện {path.name}. Hãy chạy lại setup.bat.")
        self._path = path
        self.model = YOLO(path)
        self.names = {i: name for i, name in self.model.names.items() if name in CLASSES}
        if not self.names:
            raise ValueError(f"Mô hình {path.name} không có lớp nào phần mềm biết ({', '.join(CLASSES)}).")
        self.infer_ms = 0.0
        self._votes: dict[int, deque[str]] = {}
        self._held: dict[int, tuple[int, float]] = {}  # đồ vật → (người cầm, từ lúc nào)
        self._use("cuda:0" if _gpu_works() else "cpu")

    def _use(self, device: str):
        self.device = device
        self.on_gpu = device != "cpu"
        self.device_name = torch.cuda.get_device_name(0) if self.on_gpu else "CPU"
        self.imgsz = GPU_SIZE if self.on_gpu else 480
        self.model.predictor = None
        self.reset()

    def fall_back_to_cpu(self):
        log.warning("GPU gặp lỗi, chuyển nhận diện sang CPU")
        self.model = YOLO(self._path)  # trọng số còn nằm trên GPU đang hỏng thì không chép về được
        self._use("cpu")

    @property
    def lowered(self) -> bool:
        return self.on_gpu and self.imgsz < GPU_SIZE

    def warmup(self, shape: tuple[int, int]):
        """Vài khung đầu trên GPU chậm gấp hàng chục lần, chạy trước để không mất lúc cần báo động."""
        blank, deadline = np.zeros((*shape, 3), np.uint8), time.perf_counter() + WARMUP_S
        if self.on_gpu:
            self.imgsz = GPU_SIZE
        for _ in range(2):
            self._track(blank, list(self.names))
        # Xét lần nhanh nhất: chỉ một nhịp máy bận cũng đủ làm một lần đo lên vài giây, không nói gì về sức của GPU.
        best = float("inf")
        for _ in range(8):
            self._track(blank, list(self.names))
            best = min(best, self.infer_ms)
            if best <= SLOW_GPU_MS or not self.on_gpu or time.perf_counter() > deadline:
                break
        if self.on_gpu and best > SLOW_GPU_MS:
            self.imgsz = 640
            self._track(blank, list(self.names))
            best = self.infer_ms
        self.infer_ms = best
        self.reset()

    def reset(self):
        """Gọi khi cảnh thay đổi, nếu không ID cũ sẽ bị gán cho vật khác ở cảnh mới."""
        for tracker in getattr(self.model.predictor, "trackers", []):
            tracker.reset()
        self._votes.clear()
        self._held.clear()

    def _track(self, image: np.ndarray, classes: list[int]):
        start = time.perf_counter()
        # Không truyền conf: chế độ track tự dùng 0,1 vì ByteTrack cần cả hộp điểm thấp để nối qua lúc bị che.
        result = self.model.track(image, persist=True, tracker=str(CONFIG / "bytetrack.yaml"), classes=classes,
                                  imgsz=self.imgsz, device=self.device, quantize=16 if self.on_gpu else None,
                                  verbose=False)[0]
        self.infer_ms = (time.perf_counter() - start) * 1000
        return result.boxes

    def detect(self, image: np.ndarray, groups: tuple[str, ...], t: float) -> list[Detection]:
        classes = [i for i, name in self.names.items() if CLASSES[name].group in groups]
        if not classes:  # classes=[] bị thư viện hiểu là "mọi lớp"
            return []
        boxes = self._track(image, classes)
        if boxes.id is None:
            return []
        if len(self._votes) > 1000:
            self._votes.clear()
        bottom = image.shape[0] - EDGE_PX
        found = []
        for track_id, cls, conf, box in zip(boxes.id.int().tolist(), boxes.cls.int().tolist(), boxes.conf.tolist(),
                                            boxes.xyxy.tolist()):
            votes = self._votes.setdefault(track_id, deque(maxlen=15))
            votes.append(self.names[cls])
            name = Counter(votes).most_common(1)[0][0]  # để ô tô không nhấp nháy thành xe tải
            found.append(Detection(track_id, name, tuple(box), conf, truncated=box[3] >= bottom))
        return self._mark_held(drop_riders(found), t)

    def _mark_held(self, detections: list[Detection], t: float) -> list[Detection]:
        people = [d for d in detections if d.cls == "person"]
        held = {}
        for d in detections:
            if d.group == "object" and (owner := next((p for p in people if is_held(d, p)), None)):
                before = self._held.get(d.track_id)
                held[d.track_id] = before if before and before[0] == owner.track_id else (owner.track_id, t)
                if t - held[d.track_id][1] >= HELD_AFTER_S:
                    d.attached_to = owner.track_id
        self._held = held
        return detections


def is_held(item: Detection, person: Detection) -> bool:
    x1, y1, x2, y2 = person.box
    cx, cy = (item.box[0] + item.box[2]) / 2, (item.box[1] + item.box[3]) / 2
    return x1 <= cx <= x2 and y1 <= cy <= y2 and y2 - item.box[3] > HELD_LIFT * (y2 - y1)


def drop_riders(detections: list[Detection]) -> list[Detection]:
    """Người ngồi trên xe hai bánh đi liền với xe: chỉ giữ xe, nếu không hai bên sẽ "sắp va chạm" mãi."""
    bikes = [d.box for d in detections if d.cls in ("bicycle", "motorcycle")]

    def riding(p: Detection) -> bool:
        x1, _, x2, y2 = p.box
        return any(min(x2, b[2]) - max(x1, b[0]) >= RIDER_OVERLAP * (x2 - x1) and b[1] <= y2 <= b[3] for b in bikes)
    return [d for d in detections if d.cls != "person" or not riding(d)]


def _gpu_works() -> bool:
    """torch.cuda.is_available() vẫn True khi GPU không được bản torch này hỗ trợ, nên phải tính thử."""
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.ones(8, 8, device="cuda").half().matmul(torch.ones(8, 8, device="cuda").half()).sum().item())
    except RuntimeError:
        log.exception("GPU có mặt nhưng không tính được, dùng CPU")
        return False
