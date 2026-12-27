"""Vẽ lên video. Hình học tính trên mặt sàn rồi chiếu ngược về ảnh, nên mũi tên bám đúng phối cảnh."""
import os
import unicodedata
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .contracts import Detection, Prediction, RiskPair, TrackState
from .ground import Ground
from .settings import STEP_S
from .sharpen import sharpen

FONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
BLUE, YELLOW, RED, GREEN, GRAY, WHITE, DARK = (
    (246, 130, 59), (21, 204, 250), (68, 68, 239), (94, 197, 34), (128, 114, 107), (243, 237, 230), (22, 17, 14))
TRAIL_POINTS = round(3 / STEP_S)
MAX_SIDE = 1280


@lru_cache(maxsize=1024)
def text_box(text: str, size: int, color, background, bold: bool = False) -> np.ndarray:
    """Ảnh nhãn chữ. Dùng Pillow vì cv2.putText biến "VA CHẠM" thành "VA CH???M"."""
    font = ImageFont.truetype(os.path.join(FONTS, "segoeuib.ttf" if bold else "segoeui.ttf"), size)
    text = unicodedata.normalize("NFC", text)
    ascent, descent = font.getmetrics()
    pad = max(3, size // 4)
    image = Image.new("RGB", (round(font.getlength(text)) + 2 * pad, ascent + descent + pad // 2), background[::-1])
    ImageDraw.Draw(image).text((pad, pad // 4), text, font=font, fill=color[::-1])
    return np.asarray(image)[:, :, ::-1].copy()


def paste(canvas: np.ndarray, sprite: np.ndarray, x: float, y: float):
    """Dán nhãn với góc trên-trái ở (x, y), đẩy vào trong nếu lố mép."""
    sprite = sprite[:canvas.shape[0], :canvas.shape[1]]
    h, w = sprite.shape[:2]
    x, y = int(np.clip(x, 0, canvas.shape[1] - w)), int(np.clip(y, 0, canvas.shape[0] - h))
    canvas[y:y + h, x:x + w] = sprite


def _dashed_box(canvas, box, color):
    x1, y1, x2, y2 = box
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]], float)
    for a, b in zip(corners[:-1], corners[1:]):
        n = max(2, int(np.linalg.norm(b - a) // 8))
        for k in range(0, n, 2):
            p, q = a + (b - a) * k / n, a + (b - a) * min(k + 1, n) / n
            cv2.line(canvas, tuple(map(int, p)), tuple(map(int, q)), color, 2, cv2.LINE_AA)


class Overlay:
    """Một khung hình đang vẽ, đã thu về tối đa 1280 px để nén nhanh và chữ có cỡ đều nhau."""

    def __init__(self, image: np.ndarray, ground: Ground):
        side = max(image.shape[:2])
        self.scale = min(1.0, MAX_SIDE / side)
        size = (round(image.shape[1] * self.scale), round(image.shape[0] * self.scale))
        self.canvas = cv2.resize(image, size, interpolation=cv2.INTER_AREA) if self.scale < 1 else image.copy()
        self.ground = ground
        self._labels: list[tuple[int, int, int, int]] = []

    def _name(self, sprite: np.ndarray, x: float, y: float):
        """Dán tên phía trên hộp; hai người đứng sát nhau thì xếp tên chồng lên cao dần cho khỏi đè."""
        h, w = sprite.shape[:2]
        x, y = max(int(x), 0), max(int(y) - h, 0)
        for x1, y1, x2, y2 in sorted(self._labels, key=lambda box: -box[1]):
            if x < x2 and x + w > x1 and y < y2 and y + h > y1:
                y = y1 - h - 1 if y1 > h else y2 + 1
        self._labels.append((x, y, x + w, y + h))
        paste(self.canvas, sprite, x, y)

    def _floor(self, xy: np.ndarray) -> np.ndarray:
        """Điểm sàn → pixel trên khung vẽ, cắt ở điểm đầu tiên lọt ra sau ống kính."""
        px, ok = self.ground.to_image(np.asarray(xy, float).reshape(-1, 2))
        stop = len(ok) if ok.all() else int(np.argmin(ok))
        return np.clip(px[:stop] * self.scale, -20000, 20000).round().astype(np.int32)

    def skipped(self, detections: list[Detection]):
        """Vật thấy được nhưng không dùng để đo: mất chân hoặc đang được cầm."""
        for d in detections:
            if d.truncated or d.attached_to is not None:
                box = [round(v * self.scale) for v in d.box]
                cv2.rectangle(self.canvas, box[:2], box[2:], GRAY, 1, cv2.LINE_AA)
                paste(self.canvas, text_box("không thấy chân" if d.truncated else "đang cầm", 15, WHITE, GRAY),
                      box[0], box[1])

    def track(self, track: TrackState, prediction: Prediction | None, danger: bool, horizon_s: float):
        color = RED if danger else GREEN if track.usable else GRAY
        trail = self._floor(track.trail[-TRAIL_POINTS:] + [tuple(track.x[:2])])
        if len(trail) > 1:
            cv2.polylines(self.canvas, [trail], False, BLUE, 3, cv2.LINE_AA)
        if prediction is not None and not track.still:
            self._path(track, prediction, RED if danger else YELLOW if track.usable else GRAY, horizon_s)

        box = np.array(track.box) * self.scale
        foot = self._floor(track.x[:2])
        if track.lost and len(foot):
            shift = foot[0] - np.array([(box[0] + box[2]) / 2, box[3]])
            _dashed_box(self.canvas, box + np.tile(shift, 2), color)
        else:
            cv2.rectangle(self.canvas, tuple(map(int, box[:2])), tuple(map(int, box[2:])), color, 2, cv2.LINE_AA)
        label = text_box(f"{track.info.label} #{track.id}", 18, WHITE if danger else DARK, color, True)
        self._name(label, box[0], box[1])

    def _path(self, track: TrackState, prediction: Prediction, color, horizon_s: float):
        keep = (prediction.times >= 0.5 - 1e-9) & (prediction.times <= horizon_s + 1e-9)
        mean, sigma = prediction.mean[keep], prediction.sigma[keep, None]
        if len(mean) < 2:
            return
        ahead = np.gradient(mean, axis=0)
        side = np.stack([-ahead[:, 1], ahead[:, 0]], -1) / (np.linalg.norm(ahead, axis=1, keepdims=True) + 1e-9)
        left, right = self._floor(mean + side * sigma), self._floor(mean - side * sigma)
        cone = np.concatenate([left, right[::-1]])
        x, y, w, h = cv2.boundingRect(cone) if len(left) > 1 and len(right) > 1 else (0, 0, 0, 0)
        x1, y1 = max(x, 0), max(y, 0)
        region = self.canvas[y1:max(y + h, 0), x1:max(x + w, 0)]
        if region.size:
            filled = region.copy()
            cv2.fillPoly(filled, [cone], color, cv2.LINE_AA, offset=(-x1, -y1))
            cv2.addWeighted(filled, 0.25, region, 0.75, 0, region)
        path = self._floor(np.concatenate([[track.x[:2]], mean]))
        if len(path) > 1:
            cv2.polylines(self.canvas, [path], False, color, 3, cv2.LINE_AA)
            # Mũi tên lấy hướng của đoạn cuối đủ dài, vì hai điểm liền nhau có thể trùng một pixel.
            tail = next((p for p in path[-2::-1] if np.linalg.norm(path[-1] - p) >= 14), None)
            if tail is not None:
                length = np.linalg.norm(path[-1] - tail)
                cv2.arrowedLine(self.canvas, tuple(map(int, tail)), tuple(map(int, path[-1])), color, 3, cv2.LINE_AA,
                                tipLength=14 / length)

    def collision(self, pair: RiskPair):
        point = self._floor(pair.point)
        label = text_box(f"VA CHẠM SAU {pair.ttc:.1f}s", 26, WHITE, RED, True)
        if not len(point):
            paste(self.canvas, label, self.canvas.shape[1] / 2, self.canvas.shape[0])
            return
        x, y = map(int, point[0])
        for color, width in ((WHITE, 9), (RED, 5)):
            cv2.line(self.canvas, (x - 16, y - 16), (x + 16, y + 16), color, width, cv2.LINE_AA)
            cv2.line(self.canvas, (x - 16, y + 16), (x + 16, y - 16), color, width, cv2.LINE_AA)
        paste(self.canvas, label, x - label.shape[1] / 2, y + 26)

    def signal_lost(self):
        """Khung cuối đứng im mà trông như đang chạy là lỗi nguy hiểm nhất của hệ thống cảnh báo."""
        self.canvas = cv2.convertScaleAbs(self.canvas, alpha=0.35)
        label = text_box("MẤT TÍN HIỆU", 44, WHITE, RED, True)
        paste(self.canvas, label, (self.canvas.shape[1] - label.shape[1]) / 2,
              (self.canvas.shape[0] - label.shape[0]) / 2)


def draw(image, ground, detections, tracks, predictions, pairs, settings) -> np.ndarray:
    view = Overlay(image, ground)
    if settings.sharpen_on:
        sharpen(view.canvas, settings.sharpen_level)  # trước khi vẽ, để chữ và nét vẽ không bị gắt
    in_danger = {n for pair in pairs for n in (pair.a, pair.b)}
    view.skipped(detections)
    for track in sorted(tracks, key=lambda track: track.id in in_danger):
        if track.attached_to is None and not track.truncated:
            view.track(track, predictions.get(track.id), track.id in in_danger, settings.horizon_s)
    for pair in pairs:
        view.collision(pair)
    return view.canvas
