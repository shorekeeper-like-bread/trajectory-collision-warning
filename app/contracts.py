"""Dữ liệu chuyền giữa các tầng. Toạ độ sàn tính bằng mét: x sang phải, y ra xa camera."""
from dataclasses import dataclass, field

import numpy as np

from .settings import CLASSES, ClassInfo


@dataclass(slots=True)
class Detection:
    track_id: int
    cls: str
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 theo pixel gốc
    conf: float
    truncated: bool = False                 # chân nằm ngoài khung, điểm chạm sàn không có thật
    attached_to: int | None = None          # track_id của người đang cầm hoặc đeo vật này

    @property
    def group(self) -> str:
        return CLASSES[self.cls].group

    @property
    def foot(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, self.box[3]

    @property
    def size(self) -> float:
        """Chiều cao thật tính bằng pixel. Người bị mép trên khung cắt mất đầu thì bước chân vẫn lắc như cũ."""
        x1, y1, x2, y2 = self.box
        return max(y2 - y1, 2.5 * (x2 - x1)) if self.cls == "person" else y2 - y1


@dataclass(slots=True)
class Frame:
    image: np.ndarray
    t: float                                 # giây, luôn tăng trong một nguồn
    seq: int
    epoch: int = 0                           # đổi khi cảnh đứt đoạn (lặp video, nối lại): mọi track cũ hết giá trị
    detections: list[Detection] | None = None  # chỉ nguồn mô phỏng điền sẵn, khi đó bỏ qua YOLO


@dataclass(slots=True)
class TrackState:
    id: int
    cls: str
    box: tuple[float, float, float, float]
    x: np.ndarray                            # [x, y, vx, vy]; vận tốc đã về 0 nếu đang đứng yên
    P: np.ndarray
    age_s: float
    still: bool
    usable: bool                             # đủ tin cậy để báo động
    lost: bool                               # khung này không có số đo dùng được, đang chạy theo dự đoán
    truncated: bool                          # khung này thấy người nhưng không thấy chân
    attached_to: int | None
    sigma_floor: float
    trail: list[tuple[float, float]] = field(default_factory=list)  # cách nhau đúng 0,1 giây

    @property
    def info(self) -> ClassInfo:
        return CLASSES[self.cls]

    @property
    def group(self) -> str:
        return CLASSES[self.cls].group


@dataclass(slots=True)
class Prediction:
    times: np.ndarray   # (K,) giây tính từ hiện tại, bắt đầu bằng 0
    mean: np.ndarray    # (K, 2)
    sigma: np.ndarray   # (K,)


@dataclass(slots=True)
class RiskPair:
    a: int
    b: int
    ttc: float
    dcpa: float
    point: tuple[float, float]
    active: bool


@dataclass(slots=True)
class Event:
    pair: RiskPair
    labels: tuple[str, str]
