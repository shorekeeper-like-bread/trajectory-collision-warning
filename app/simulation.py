"""Thế giới mô phỏng. Nguồn "Mô phỏng" trên giao diện và bộ kiểm thử cảnh báo dùng chung các kịch bản này."""
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from .contracts import Detection, Frame
from .ground import Ground, calibrate, virtual_camera
from .overlay import DARK, WHITE, paste, text_box
from .sources import PacedSource

FRAME_W, FRAME_H = 1280, 720
CAMERA = (2.2, 24.0)                         # cao m, chúi độ: thấy trọn người từ 2,5 đến 7 m
HEIGHTS = {"person": 1.65, "sports ball": 0.22, "car": 1.5}
ASPECT = {"person": 0.36, "sports ball": 1.0, "car": 1.6}


def heading(angle: np.ndarray, depth: float = 0.45) -> np.ndarray:
    """Hướng đi. Phần đi dọc theo trục máy bị thu nhỏ để người không ra khỏi khung hình."""
    return np.stack([np.cos(angle), depth * np.sin(angle)], -1)


def _side(rng, n):
    return rng.choice([-1.0, 1.0], n)


def _speed(rng, n, low=0.9, high=1.4):
    return rng.uniform(low, high, (n, 1))


def _meeting(rng, n):
    return np.stack([rng.uniform(-0.7, 0.7, n), rng.uniform(4, 6, n)], -1)


# Mỗi hàm nhận (bộ sinh ngẫu nhiên, số lượt n, thời gian t dạng (T, 1, 1), giây va chạm) và trả về
# đường đi của hai đối tượng, mỗi đường (T, n, 2) mét.

def _cat_mat(rng, n, t, hit):
    point, a = _meeting(rng, n), rng.uniform(0, 2 * np.pi, n)
    b = a + rng.uniform(np.pi / 3, np.pi, n) * _side(rng, n)
    return (point - heading(a) * _speed(rng, n) * (hit - t),
            point + rng.normal(0, 0.12, (n, 2)) - heading(b) * _speed(rng, n) * (hit - t))


def _nguoi_dung(rng, n, t, hit):
    point, a = _meeting(rng, n), rng.uniform(0, 2 * np.pi, n)
    return point - heading(a) * _speed(rng, n) * (hit - t), point + rng.normal(0, 0.12, (n, 2)) + 0 * t


def _doi_huong(rng, n, t, hit, stand):
    point, a, speed = _meeting(rng, n), rng.uniform(0, 2 * np.pi, n), _speed(rng, n)
    after = point - heading(a) * speed * (hit - t)
    corner = point - heading(a) * speed * (hit - 2.0)
    turn = heading(a + _side(rng, n) * rng.uniform(1.0, np.pi / 2, n))
    before = corner + 0 * t if stand else corner - turn * speed * (2.0 - t)
    return np.where(t >= 2.0, after, before), point + rng.normal(0, 0.12, (n, 2)) + 0 * t


def _re_huong(rng, n, t, hit):
    return _doi_huong(rng, n, t, hit, stand=False)


def _dung_roi_di(rng, n, t, hit):
    return _doi_huong(rng, n, t, hit, stand=True)


def _bong_lan(rng, n, t, hit):
    point = np.stack([rng.uniform(-0.5, 0.5, n), rng.uniform(3.2, 5, n)], -1)
    a = np.pi * rng.integers(0, 2, n) + rng.normal(0, 0.4, n)
    return point - heading(a, 0.5) * _speed(rng, n, 0.6, 3.0) * (hit - t), point + 0 * t


def _xe_cat_nhau(rng, n, t, hit):
    point = np.stack([rng.uniform(-3, 3, n), rng.uniform(14, 24, n)], -1)
    a = np.pi * rng.integers(0, 2, n) + rng.normal(0, 0.15, n)
    b = -np.pi / 2 + rng.normal(0, 0.3, n)
    return (point - heading(a, 1.0) * _speed(rng, n, 4, 10) * (hit - t),
            point - heading(b, 1.0) * _speed(rng, n, 3, 5) * (hit - t))


def _song_song(rng, n, t, hit):
    v = 1.25 * heading(rng.uniform(-0.5, 0.5, n) + np.pi * rng.integers(0, 2, n), 0.35)
    middle = np.stack([rng.uniform(-0.5, 0.5, n), rng.uniform(4, 6.5, n)], -1) + v * (t - 2.5)
    beside = np.stack([-v[:, 1], v[:, 0]], -1)
    beside *= 0.33 / np.linalg.norm(beside, axis=-1, keepdims=True)
    return middle + beside, middle - beside


def _dung_yen(rng, n, t, hit):
    a = np.stack([rng.uniform(-1.5, 1.5, n), rng.uniform(5, 9, n)], -1)
    return a + 0 * t, a + 1.1 * heading(rng.uniform(0, 2 * np.pi, n), 0.6) + 0 * t


def _luot_qua(rng, n, t, hit):
    side, y = _side(rng, n), rng.uniform(4, 6, n)
    return (np.stack([-3.5 * side, y], -1) + np.stack([1.25 * side, 0 * y], -1) * t,
            np.stack([0 * y, y + 1.6], -1) + 0 * t)


def _nguoc_chieu(rng, n, t, hit):
    side, y = _side(rng, n), rng.uniform(4, 5.5, n)
    v = np.stack([1.2 * side, 0 * y], -1)
    return np.stack([-3.6 * side, y], -1) + v * t, np.stack([3.6 * side, y + 1.5], -1) - v * t


def _nhay_id(rng, n, t, hit):
    path = np.stack([np.full(n, -3.0), rng.uniform(4.5, 6.5, n)], -1) + np.array([1.2, 0.0]) * t
    direction = heading(np.pi + rng.uniform(-1.9, 1.9, n), 0.6)
    landed = path[np.argmax(t[:, 0, 0] >= 2.5)] + direction * rng.uniform(0.7, 3, (n, 1))
    outward = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
    third = landed + outward * rng.uniform(1.2, 2.5, (n, 1)) + rng.normal(0, 0.3, (n, 2))
    return np.where(t >= 2.5, landed, path), third + 0 * t


@dataclass(frozen=True)
class Scenario:
    title: str
    paths: Callable
    duration: float
    hit: float | None = None                 # giây hai vật gặp nhau; None nghĩa là phải im
    walking: tuple[float, float] = (1, 1)    # mức lắc theo nhịp bước chân
    classes: tuple[str, str] = ("person", "person")
    camera: tuple[float, float] = CAMERA


SCENARIOS = {
    "cat_mat": Scenario("Hai người cắt mặt nhau", _cat_mat, 4.2, 4.0),
    "nguoi_dung": Scenario("Đi thẳng vào người đang đứng", _nguoi_dung, 4.2, 4.0, (1, 0)),
    "re_huong": Scenario("Đang đi thì rẽ vào người khác", _re_huong, 4.7, 4.5, (1, 0)),
    "dung_roi_di": Scenario("Đang đứng thì bước vào người khác", _dung_roi_di, 4.7, 4.5, (1, 0)),
    "bong_lan": Scenario("Bóng lăn vào người", _bong_lan, 4.2, 4.0, (0, 0), ("sports ball", "person")),
    "xe_cat_nhau": Scenario("Hai ô tô cắt nhau", _xe_cat_nhau, 4.2, 4.0, (0, 0), ("car", "car"), (6.0, 22.0)),
    "song_song": Scenario("Hai người đi cạnh nhau", _song_song, 5.0),
    "dung_yen": Scenario("Hai người đứng nói chuyện", _dung_yen, 10.0, walking=(0, 0)),
    "luot_qua": Scenario("Đi ngang qua người đang đứng", _luot_qua, 6.0, walking=(1, 0)),
    "nguoc_chieu": Scenario("Đi ngược chiều, tránh nhau 1,5 m", _nguoc_chieu, 6.0),
    "nhay_id": Scenario("Phần mềm bám nhầm người (nhảy ID)", _nhay_id, 5.0, walking=(1, 0)),
}


@dataclass
class World:
    scenario: Scenario
    t: np.ndarray         # (T,)
    floor: np.ndarray     # (T, n, 2 đối tượng, 2) vị trí thật, mét
    feet: np.ndarray      # (T, n, 2, 2) điểm chân đo được, pixel, đã có nhiễu
    heights: np.ndarray   # (T, n, 2) chiều cao hộp, pixel

    def detections(self, k: int, trial: int, first_id: int = 1) -> list[Detection]:
        """Hộp mà YOLO sẽ thấy: bị cắt ở mép khung, và mất hẳn khi ra ngoài quá nửa người."""
        out = []
        for i, cls in enumerate(self.scenario.classes):
            (u, v), h = self.feet[k, trial, i], self.heights[k, trial, i]
            top, bottom = max(v - h, 0.0), min(v, FRAME_H)
            if 0 <= u <= FRAME_W and bottom - top >= 0.4 * h:
                half = h * ASPECT[cls] / 2
                box = tuple(map(float, (u - half, top, u + half, bottom)))
                out.append(Detection(first_id + i, cls, box, 0.9, truncated=bool(v >= FRAME_H - 3)))
        return out


def simulate(name: str, trials: int, fps: float, rng: np.random.Generator, duration: float | None = None) -> World:
    scenario = SCENARIOS[name]
    t = np.arange(int((duration or scenario.duration) * fps)) / fps
    floor = np.stack(scenario.paths(rng, trials, t[:, None, None], scenario.hit), axis=2)
    camera = virtual_camera(*scenario.camera, FRAME_W, FRAME_H)
    feet = camera.to_image(floor.reshape(-1, 2))[0].reshape(floor.shape)
    heights = _pixel_height(floor, np.array([HEIGHTS[c] for c in scenario.classes]), *scenario.camera)

    # Rung tương quan của hộp YOLO cộng nhịp bước chân khi đi.
    keep = np.exp(-1 / fps / 0.08)
    noise = rng.normal(size=feet.shape)
    for k in range(1, len(t)):
        noise[k] = keep * noise[k - 1] + np.sqrt(1 - keep ** 2) * noise[k]
    noise *= np.maximum(1.0, 0.01 * heights)[..., None]
    phase = rng.uniform(0, 2 * np.pi, (1, trials, 2))
    sway = np.array(scenario.walking) * heights
    clock = 2 * np.pi * t[:, None, None]
    noise[..., 1] += 0.015 * sway * np.sin(1.8 * clock + phase)
    noise[..., 0] += 0.012 * sway * np.sin(0.9 * clock + phase)
    return World(scenario, t, floor, feet + noise, heights)


def _pixel_height(floor, tall, cam_h, pitch_deg):
    f = FRAME_W / 2 / np.tan(np.radians(32.5))
    s, c = np.sin(np.radians(pitch_deg)), np.cos(np.radians(pitch_deg))
    y = floor[..., 1]

    def row(z):
        return f * ((cam_h - z) * c - y * s) / np.maximum(y * c + (cam_h - z) * s, 0.05)
    return np.abs(row(0.0) - row(tall))


# --- Nguồn "Mô phỏng" trên giao diện -----------------------------------------------------------------------------

# Không có xe_cat_nhau vì kịch bản đó cần camera đặt cao 6 m, khác các kịch bản còn lại.
PLAYLIST = ("cat_mat", "song_song", "bong_lan", "nguoc_chieu", "re_huong", "dung_yen", "nguoi_dung", "luot_qua",
            "dung_roi_di", "nhay_id")
SHIRTS = ((168, 120, 66), (92, 148, 190))


class SimSource(PacedSource):
    key, title = "sim", "Mô phỏng"

    def __init__(self):
        super().__init__(fps=30)
        self.camera = virtual_camera(*CAMERA, FRAME_W, FRAME_H)
        self._floor = _floor_image(self.camera)
        self._rng = np.random.default_rng(0)  # hạt cố định: lần nào cũng chiếu đúng các lượt đã kiểm thử
        self._round = -1
        self._first = 0
        self._world = self._next_world()

    def _next_world(self) -> World:
        self._round += 1
        scenario = SCENARIOS[name := PLAYLIST[self._round % len(PLAYLIST)]]
        duration = scenario.hit + 2 if scenario.hit else min(scenario.duration, 6)
        return simulate(name, 1, self.fps, self._rng, duration)

    def frame_at(self, index: int) -> Frame:
        while index - self._first >= len(self._world.t):
            self._first += len(self._world.t)
            self._world = self._next_world()
            self.epoch += 1  # người mới bước vào cảnh, track cũ không còn nghĩa
        k = index - self._first
        detections = self._world.detections(k, 0, first_id=2 * self._round + 1)
        return Frame(self._draw(k), index / self.fps, index, self.epoch, detections)

    @property
    def replaying(self) -> bool:
        return self._round >= len(PLAYLIST)

    def rewind(self):
        pass  # mô phỏng chạy mãi, không có điểm kết thúc

    def preset(self) -> Ground:
        """Mặt sàn đã căn sẵn bằng ô vuông 2 × 2 m trước máy."""
        square = np.array([[-1, 3], [1, 3], [1, 5], [-1, 5]], float)
        return calibrate(self.camera.to_image(square)[0], 2.0, 2.0, FRAME_W, FRAME_H)[0]

    def _draw(self, k: int) -> np.ndarray:
        image = self._floor.copy()
        world, scenario = self._world, self._world.scenario
        order = np.argsort(-world.floor[k, 0, :, 1])  # xa vẽ trước, gần đè lên
        for i in order:
            foot = self.camera.to_image(world.floor[k, 0, i][None])[0][0]
            _figure(image, foot, world.heights[k, 0, i], scenario.classes[i], SHIRTS[i],
                    scenario.walking[i] * np.sin(2 * np.pi * 0.9 * world.t[k]))
        verdict = "phải báo động" if scenario.hit else "phải im lặng"
        paste(image, text_box(f"MÔ PHỎNG: {scenario.title} ({verdict})", 24, WHITE, DARK, True), 12, FRAME_H)
        return image


def _floor_image(camera: Ground) -> np.ndarray:
    image = np.full((FRAME_H, FRAME_W, 3), (58, 52, 47), np.uint8)
    lines = [([x, y0], [x, y1]) for x in range(-12, 13) for y0, y1 in ((1.0, 14.0),)]
    lines += [([-12, y], [12, y]) for y in range(1, 15)]
    ends = camera.to_image(np.array(lines, float).reshape(-1, 2))[0].reshape(-1, 2, 2)
    for a, b in ends.round().astype(int).tolist():
        cv2.line(image, a, b, (86, 78, 70), 2, cv2.LINE_AA)
    return image


def _figure(image, foot, height, cls, color, swing):
    """Hình người đơn giản đứng trên điểm chân, hoặc quả bóng."""
    u, v = foot
    at = lambda dx, dy: (round(u + dx * height), round(v - dy * height))
    if cls == "sports ball":
        cv2.circle(image, at(0, 0.5), max(2, round(height / 2)), (60, 140, 235), -1, cv2.LINE_AA)
        return
    cv2.ellipse(image, at(0, 0), (round(0.17 * height), round(0.045 * height)), 0, 0, 360, (40, 36, 32), -1, cv2.LINE_AA)
    limb = max(2, round(0.075 * height))
    for side in (-1, 1):
        cv2.line(image, at(0.035 * side, 0.48), at(0.06 * side * (1 + 0.8 * swing * side), 0.03), (62, 54, 50), limb,
                 cv2.LINE_AA)
        cv2.line(image, at(0.09 * side, 0.78), at((0.13 + 0.05 * swing * side) * side, 0.48), color,
                 max(2, round(0.05 * height)), cv2.LINE_AA)
    cv2.line(image, at(0, 0.52), at(0, 0.76), color, max(3, round(0.19 * height)), cv2.LINE_AA)
    cv2.circle(image, at(0, 0.92), max(2, round(0.075 * height)), (150, 180, 214), -1, cv2.LINE_AA)
