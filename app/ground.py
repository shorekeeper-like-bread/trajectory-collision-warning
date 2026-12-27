"""Phép chiếu giữa ảnh và mặt sàn: căn 4 điểm, camera ảo, tự đoán góc máy, phát hiện máy bị xê dịch."""
import hashlib
import json
import math
from datetime import datetime

import cv2
import numpy as np

from .settings import (BOX_NOISE, CONFIG, PERSON_HEIGHT, PIXEL_NOISE, QUICK_FOV, QUICK_H, QUICK_PITCH, read_json,
                       write_atomic)

REF_WIDTH = 640
MIN_MATCHES = 25


def largest_eig(m: np.ndarray) -> np.ndarray:
    """Trị riêng lớn nhất của ma trận 2×2 đối xứng (cho phép nhiều ma trận xếp chồng)."""
    a, b, c = m[..., 0, 0], m[..., 0, 1], m[..., 1, 1]
    return (a + c) / 2 + np.sqrt(((a - c) / 2) ** 2 + b ** 2)


class Ground:
    """H được chia để w = 1 tại một điểm chắc chắn nằm trên sàn, nên w ≤ 0 nghĩa là trên đường chân trời."""

    def __init__(self, H: np.ndarray, ref_px, mode: str, camera=None, rect=None):
        ref = H @ np.array([ref_px[0], ref_px[1], 1.0])
        self.H = H / ref[2]
        G = np.linalg.inv(H)
        self.G = G / (G[2] @ np.array([ref[0] / ref[2], ref[1] / ref[2], 1.0]))
        self.mode = mode
        self.camera = camera  # (độ cao m, góc chúi độ), chỉ có ở Test Nhanh
        self.rect = rect      # (rộng, dài) của hình đã căn, chỉ có ở chế độ mét

    def measure(self, feet: np.ndarray, sizes: np.ndarray):
        """Điểm chân (N, 2) → vị trí sàn, hiệp phương sai nhiễu theo phối cảnh, mặt nạ điểm nằm trên sàn."""
        H = self.H
        q = feet @ H[:, :2].T + H[:, 2]
        ok = q[:, 2] > 1e-6
        w = np.where(ok, q[:, 2], 1.0)
        xy = q[:, :2] / w[:, None]
        J = (H[:2, :2] - xy[:, :, None] * H[2, :2]) / w[:, None, None]
        var = np.maximum(PIXEL_NOISE, BOX_NOISE * sizes) ** 2
        return xy, np.einsum("nij,nkj->nik", J, J) * var[:, None, None], ok

    def to_image(self, xy: np.ndarray):
        """Điểm sàn (N, 2) → pixel và mặt nạ điểm nằm trước ống kính."""
        q = xy @ self.G[:, :2].T + self.G[:, 2]
        ok = q[:, 2] > 1e-3
        return np.clip(q[:, :2] / np.where(ok, q[:, 2], 1.0)[:, None], -1e5, 1e5), ok

    def view_polygon(self, frame_w: int, frame_h: int, max_sigma: float) -> list[list[float]]:
        """Vùng sàn camera thấy được và đủ chính xác, đi vòng từ mép dưới ảnh lên."""
        rows, cols = 61, 9
        px = np.stack(np.meshgrid(np.linspace(0, frame_w, cols), np.linspace(frame_h, 0, rows)), -1).reshape(-1, 2)
        xy, R, ok = self.measure(px, np.zeros(len(px)))
        good = (ok & (largest_eig(R) <= max_sigma ** 2)).reshape(rows, cols)
        xy = xy.reshape(rows, cols, 2)
        reach = np.cumprod(good, axis=0).sum(axis=0) - 1  # hàng cao nhất còn tốt, tính liền từ dưới lên
        use = np.flatnonzero(reach >= 1)
        if len(use) < 2:
            return []
        return np.concatenate([xy[0, use], xy[reach[use], use][::-1]]).round(2).tolist()


def virtual_camera(h: float, pitch_deg: float, frame_w: int, frame_h: int) -> Ground:
    f = max(frame_w, frame_h) / 2 / math.tan(math.radians(QUICK_FOV / 2))
    s, c = math.sin(math.radians(pitch_deg)), math.cos(math.radians(pitch_deg))
    cx, cy = frame_w / 2, frame_h / 2
    G = np.array([[f, cx * c, cx * h * s],
                  [0, -f * s + cy * c, f * h * c + cy * h * s],
                  [0, c, h * s]])
    return Ground(np.linalg.inv(G), (cx, frame_h), "quick", camera=(h, pitch_deg))


# --- Căn 4 điểm -------------------------------------------------------------------------------------------------

def order_corners(points) -> np.ndarray:
    """Bấm theo thứ tự nào cũng ra [gần-trái, gần-phải, xa-phải, xa-trái]."""
    p = np.asarray(points, float)
    d = p - p.mean(axis=0)
    p = p[np.argsort(np.arctan2(d[:, 1], d[:, 0]))]  # trục y của ảnh hướng xuống nên đây là chiều kim đồng hồ
    near = int(np.argmax(p[:, 1] + np.roll(p[:, 1], -1)))  # cạnh thấp nhất trong ảnh là cạnh gần máy
    return np.array([p[(near + 1) % 4], p[near], p[near - 1], p[near - 2]])


def calibrate(points, width_m: float, depth_m: float, frame_w: int, frame_h: int):
    """Trả về (Ground, 4 góc đã sắp, sai số ước tính m). ValueError kèm câu giải thích nếu 4 điểm không dùng được."""
    corners = order_corners(points)
    edges = np.roll(corners, -1, axis=0) - corners
    after = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * after[:, 1] - edges[:, 1] * after[:, 0]
    sine = cross / (np.linalg.norm(edges, axis=1) * np.linalg.norm(after, axis=1) + 1e-9)
    if not (np.all(sine > 0.05) or np.all(sine < -0.05)):
        raise ValueError("4 điểm chưa tạo thành một hình tứ giác. Hãy bấm đúng 4 góc của hình chữ nhật trên sàn.")
    if cv2.contourArea(corners.astype(np.float32)) < 0.01 * frame_w * frame_h:
        raise ValueError("Hình vừa chọn quá nhỏ nên sai số sẽ rất lớn. Hãy chọn hình to hơn hoặc gần máy hơn.")

    floor = np.array([[0, 0], [width_m, 0], [width_m, depth_m], [0, depth_m]], np.float32)

    def solve(px):
        return Ground(cv2.getPerspectiveTransform(px.astype(np.float32), floor), px.mean(axis=0), "metric",
                      rect=(width_m, depth_m))

    ground = solve(corners)
    # Người dùng bấm lệch cỡ 2 px là thường. Thử 200 lần xem điểm ở xa bị lệch bao nhiêu.
    target = np.array([[width_m / 2, 2 * depth_m]])
    seen, _ = ground.to_image(target)
    rng = np.random.default_rng(0)
    errors = []
    for _ in range(200):
        xy, _, ok = solve(corners + rng.normal(0, 2, (4, 2))).measure(seen, np.zeros(1))
        errors.append(np.linalg.norm(xy[0] - target[0]) if ok[0] else 1e3)
    return ground, corners, float(np.percentile(errors, 95))


def _calibration_file():
    return CONFIG / "homography.json"


def _ref_file(key: str):
    return CONFIG / "ref" / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".png")


def _small_gray(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (REF_WIDTH, round(gray.shape[0] * REF_WIDTH / gray.shape[1])), interpolation=cv2.INTER_AREA)


def save_calibration(key: str, points, width_m: float, depth_m: float, image: np.ndarray):
    frame_h, frame_w = image.shape[:2]
    ground, corners, _ = calibrate(points, width_m, depth_m, frame_w, frame_h)
    ref = _ref_file(key)
    ref.parent.mkdir(parents=True, exist_ok=True)
    # cv2.imwrite hỏng im lặng khi thư mục có dấu tiếng Việt.
    ref.write_bytes(cv2.imencode(".png", _small_gray(image))[1].tobytes())
    data = read_json(_calibration_file())
    data[key] = {"points": corners.tolist(), "width_m": width_m, "depth_m": depth_m, "frame_w": frame_w,
                 "frame_h": frame_h, "H": ground.H.tolist(), "saved_at": datetime.now().isoformat(timespec="seconds")}
    write_atomic(_calibration_file(), json.dumps(data, ensure_ascii=False, indent=2))


def load_calibration(key: str, frame_w: int, frame_h: int):
    """Trả về (Ground, DriftChecker) hoặc None nếu chưa căn. ValueError nếu khung đã đổi tỉ lệ (điện thoại xoay)."""
    saved = read_json(_calibration_file()).get(key)
    if not saved:
        return None
    scale_x, scale_y = frame_w / saved["frame_w"], frame_h / saved["frame_h"]
    if abs(scale_x / scale_y - 1) > 0.02:
        raise ValueError("Khung hình đã đổi tỉ lệ so với lúc căn sàn (điện thoại xoay dọc/ngang?).")
    points = np.array(saved["points"]) * (scale_x, scale_y)
    ground, _, _ = calibrate(points, saved["width_m"], saved["depth_m"], frame_w, frame_h)
    return ground, DriftChecker(key, points * REF_WIDTH / frame_w)


class DriftChecker:
    """So ảnh đang quay với ảnh lúc căn sàn. Máy bị xê dịch thì mọi số mét đều sai mà không ai biết."""

    def __init__(self, key: str, points: np.ndarray):
        self.points = points  # 4 góc theo tỉ lệ ảnh rộng 640
        self.orb = cv2.ORB_create(nfeatures=800)
        try:
            raw = np.fromfile(_ref_file(key), np.uint8)
            ref = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE) if raw.size else None
        except OSError:
            ref = None
        self.ref = self.orb.detectAndCompute(ref, None) if ref is not None else ((), None)

    def shift(self, image: np.ndarray) -> float | None:
        """Độ dịch lớn nhất của 4 góc, tính theo phần bề ngang khung. None nếu cảnh quá trơn để so."""
        keys, desc = self.orb.detectAndCompute(_small_gray(image), None)
        ref_keys, ref_desc = self.ref
        if desc is None or ref_desc is None or len(desc) < 2 or len(ref_desc) < 2:
            return None
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(ref_desc, desc, k=2)
        good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < MIN_MATCHES:
            return None
        A, inliers = cv2.estimateAffinePartial2D(np.float32([ref_keys[m.queryIdx].pt for m in good]),
                                                 np.float32([keys[m.trainIdx].pt for m in good]), method=cv2.RANSAC)
        if A is None or inliers.sum() < MIN_MATCHES:
            return None
        moved = self.points @ A[:, :2].T + A[:, 2]
        return float(np.linalg.norm(moved - self.points, axis=1).max() / REF_WIDTH)


# --- Tự đoán độ cao và góc chúi từ chiều cao người --------------------------------------------------------------

class CameraEstimator:
    """Người ở xa trông thấp hơn theo cách phụ thuộc độ cao và góc máy, nên suy ngược lại được hai số đó."""

    HEIGHTS = np.arange(0.8, 8.01, 0.1)
    PITCHES = np.arange(8.0, 86.0, 1.0)
    CHECKPOINTS = (20, 40, 60)

    def __init__(self, frame_w: int, frame_h: int):
        self.frame_w, self.frame_h = frame_w, frame_h
        self.samples: list[tuple[float, float]] = []  # (hàng ảnh của chân, chiều cao hộp)
        self.last_t = -math.inf
        self.done = 0

    def add(self, t: float, detections) -> tuple[float, float] | None:
        """Gom mẫu, trả về (độ cao, góc chúi) mỗi khi vừa đủ một mốc."""
        if self.done == len(self.CHECKPOINTS) or t - self.last_t < 0.2:
            return None
        for d in detections:
            x1, y1, x2, y2 = d.box
            inside = x1 > 3 and y1 > 3 and x2 < self.frame_w - 3 and y2 < self.frame_h - 3
            if d.cls == "person" and inside and d.conf >= 0.5 and y2 - y1 >= 1.6 * (x2 - x1):
                self.samples.append((y2, y2 - y1))
                self.last_t = t
        if len(self.samples) < self.CHECKPOINTS[self.done]:
            return None
        while self.done < len(self.CHECKPOINTS) and len(self.samples) >= self.CHECKPOINTS[self.done]:
            self.done += 1
        return self.fit()

    def fit(self) -> tuple[float, float]:
        foot, seen = np.array(self.samples).T
        f = max(self.frame_w, self.frame_h) / 2 / math.tan(math.radians(QUICK_FOV / 2))
        h, pitch = np.meshgrid(self.HEIGHTS, np.radians(self.PITCHES), indexing="ij")
        h_, s, c = h[..., None], np.sin(pitch)[..., None], np.cos(pitch)[..., None]
        b = (foot - self.frame_h / 2) / f
        below = s + b * c                                                # ≤ 0: chân nằm trên đường chân trời
        dist = h_ * (c - b * s) / np.where(below > 0.02, below, np.nan)
        depth = dist * c + (h_ - PERSON_HEIGHT) * s                      # ≤ 0: đầu ở sau ống kính
        head = f * ((h_ - PERSON_HEIGHT) * c - dist * s) / np.where(depth > 0.05, depth, np.nan)
        expected = np.nan_to_num(b * f - head, nan=1e4)
        misfit = np.clip(np.abs(expected - seen) / (0.05 * seen), 0, 4) ** 2
        # Nhiều cặp (độ cao, góc) cho kết quả gần như nhau, nên cần kéo nhẹ về cách đặt máy thường gặp.
        cost = (min(len(seen), 40) * misfit.mean(axis=-1) + (np.log(h / QUICK_H) / 0.5) ** 2
                + ((np.degrees(pitch) - QUICK_PITCH) / 15) ** 2)
        i, j = np.unravel_index(np.argmin(cost), cost.shape)
        return round(float(self.HEIGHTS[i]), 1), float(self.PITCHES[j])
