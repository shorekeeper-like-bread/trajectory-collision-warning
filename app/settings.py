"""Đường dẫn, hằng số của thuật toán và các cài đặt người dùng chỉnh được."""
import json
import logging
import math
import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config"
VIDEOS = ROOT / "videos"
ALERTS = ROOT / "alerts"
LOGS = ROOT / "logs"
STATIC = Path(__file__).resolve().parent / "static"


@dataclass(frozen=True)
class ClassInfo:
    label: str
    group: str
    q: float      # m²/s³: chuyển động khó đoán tới đâu
    v0: float     # m/s: vận tốc có thể có lúc mới thấy. Nhỏ quá thì xe chạy nhanh bị coi là nhảy ID
    extra: float  # m cộng vào D_safe, vì hai xe chạm nhau khi tâm còn cách cả mét


# Khoá là tên lớp của mô hình, nên mô hình riêng chỉ cần đặt đúng tên là dùng được.
CLASSES = {
    "person": ClassInfo("Người", "person", 0.1, 1.5, 0.0),
    "bicycle": ClassInfo("Xe đạp", "vehicle", 1.0, 8.0, 0.4),
    "motorcycle": ClassInfo("Xe máy", "vehicle", 1.0, 8.0, 0.4),
    "car": ClassInfo("Ô tô", "vehicle", 1.0, 8.0, 1.0),
    "bus": ClassInfo("Xe buýt", "vehicle", 1.0, 8.0, 1.4),
    "truck": ClassInfo("Xe tải", "vehicle", 1.0, 8.0, 1.4),
    "forklift": ClassInfo("Xe nâng", "vehicle", 1.0, 8.0, 1.0),  # COCO không có, dành cho mô hình riêng
    "sports ball": ClassInfo("Bóng", "object", 0.1, 3.0, 0.0),
    "bottle": ClassInfo("Chai", "object", 0.1, 3.0, 0.0),
    "chair": ClassInfo("Ghế", "object", 0.1, 3.0, 0.0),
    "backpack": ClassInfo("Balo", "object", 0.1, 3.0, 0.0),
}
GROUPS = {"person": "Người", "vehicle": "Xe cộ", "object": "Đồ vật test tại nhà"}

# --- Nhiễu và vùng tin cậy ---
PIXEL_NOISE = 2.0        # px: điểm chân rung ít nhất chừng này
BOX_NOISE = 0.02         # vật to rung nhiều hơn, theo phần chiều cao hộp
SIGMA_ALARM = 0.5        # nhiễu trên sàn quá 0,5·D_safe thì không đủ chính xác để báo động
SIGMA_SHOW = 1.0         # quá 1,0·D_safe thì vị trí vô nghĩa, không vẽ lên radar

# --- Kalman và chống nhảy ID ---
GATE = 9.21              # khi bình phương, 2 bậc tự do, 99%
REJECT_S = 0.3           # bị từ chối lâu hơn thì vật đã ở chỗ khác thật
COAST_S = 0.7            # mất dấu lâu hơn thì dự đoán không còn đáng tin
FRESH_S = 0.3            # số đo cũ hơn thì không dùng để báo động
MIN_AGE_S = 0.5          # vận tốc của track non chưa hội tụ
MIN_HITS = 5
MOVE_ON = 0.25           # m/s; hai ngưỡng khác nhau để trạng thái đứng/đi không nhấp nháy
MOVE_OFF = 0.15
TRAIL_S = 5.0            # đủ dài cho mô hình train trên ETH/UCY (quan sát 3,2 giây)
STEP_S = 0.1             # bước của đuôi lịch sử và đường dự đoán

# --- Báo động ---
CLOSING_MIN = 0.3        # m/s: hai người đi cạnh nhau có d_CPA nhỏ nhưng không áp sát
HOLD_ON_S = 0.25         # thay cho "3 khung liên tiếp" để không phụ thuộc tốc độ máy
HOLD_MAX_S = 0.5
HIDDEN_SHARE = 0.3       # người bị người đứng trước che từ chừng này trở lên thì đáy hộp không còn là chân thật
HOLD_HIDDEN_S = 0.8      # nên hai người đi cùng chiều mà che nhau thì phải nguy hiểm lâu hơn mới tin
MIN_DANGER_FRAMES = 3
LOST_ALARM_S = 1.0       # hai người che nhau đúng lúc sắp chạm là chuyện thường gặp
MERGE_DIST_M = 1.0       # ID đổi giữa chừng thì sự kiện vẫn là một

# --- Chế độ Test Nhanh ---
QUICK_FOV = 65.0         # độ, cạnh dài của khung; camera chính của điện thoại thường 60–70
QUICK_H = 2.0
QUICK_PITCH = 22.0       # đoán dốc hơn thật thì chiều sâu bị nén: đoán 30 khi thật là 20 báo giả 99%, đoán 22 chỉ 7%
PERSON_HEIGHT = 1.65

LIMITS = {
    "horizon_s": (1.0, 5.0),
    "d_safe_m": (0.3, 3.0),
    "t_warn_s": (0.5, 4.0),
    "cooldown_s": (1.0, 60.0),
    "sharpen_level": (0.5, 3.0),
    "quick_h_m": (0.8, 80.0),
    "quick_pitch_deg": (8.0, 90.0),
}


@dataclass(frozen=True)
class Settings:
    horizon_s: float = 3.0
    d_safe_m: float = 0.8
    t_warn_s: float = 2.5
    siren_on: bool = True
    cooldown_s: float = 10.0
    groups: tuple[str, ...] = ("person", "object")
    sharpen_on: bool = True
    sharpen_level: float = 1.5
    quick_auto: bool = True
    quick_h_m: float = QUICK_H
    quick_pitch_deg: float = QUICK_PITCH
    predictor: str = "kalman"
    model: dict = field(default_factory=lambda: {"weights": "models/yolo11s.pt"})

    def merged(self, patch: dict) -> "Settings":
        """Nhận phần hợp lệ của patch, kéo số về trong giới hạn. Dùng cho cả API lẫn file người dùng sửa tay."""
        new = {}
        for key, (low, high) in LIMITS.items():
            value = patch.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                new[key] = min(max(float(value), low), high)
        for key in ("siren_on", "sharpen_on", "quick_auto"):
            if isinstance(patch.get(key), bool):
                new[key] = patch[key]
        if isinstance(patch.get("groups"), (list, tuple)):
            new["groups"] = tuple(g for g in GROUPS if g in patch["groups"])
        if isinstance(patch.get("predictor"), str):
            new["predictor"] = patch["predictor"]
        if isinstance(patch.get("model"), dict) and isinstance(patch["model"].get("weights"), str):
            new["model"] = {"weights": patch["model"]["weights"]}
        merged = replace(self, **new)
        return replace(merged, t_warn_s=min(merged.t_warn_s, merged.horizon_s))

    def as_dict(self) -> dict:
        return {**asdict(self), "groups": list(self.groups)}


def write_atomic(path: Path, text: str):
    """Mất điện giữa chừng thì vẫn còn file cũ nguyên vẹn."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8")
    os.replace(part, path)


def read_json(path: Path) -> dict:
    """File hỏng thì đổi tên để người dùng còn cứu được, rồi coi như chưa có."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
        raise ValueError("không phải một đối tượng JSON")
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        broken = path.with_name(path.name + ".hong")
        log.warning("%s bị hỏng (%s), đổi tên thành %s và dùng mặc định", path.name, e, broken.name)
        try:
            os.replace(path, broken)
        except OSError:
            log.exception("Không đổi tên được %s", path)
        return {}


def load_settings() -> Settings:
    return Settings().merged(read_json(CONFIG / "settings.json"))


def save_settings(settings: Settings):
    write_atomic(CONFIG / "settings.json", json.dumps(settings.as_dict(), ensure_ascii=False, indent=2))
