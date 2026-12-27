"""Chuỗi thật từ ảnh tới còi: người cắt từ ảnh chụp, đi theo kịch bản mô phỏng, YOLO tự nhìn ra họ."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import ultralytics
from test_scenarios import seen_in_time

from app.detector import Detector
from app.ground import virtual_camera
from app.motion import MotionTracker
from app.predictor import KalmanPredictor
from app.risk import RiskEngine
from app.settings import STEP_S, Settings
from app.simulation import FRAME_H, FRAME_W, SCENARIOS, _floor_image, simulate

BOXES = ((48, 400, 247, 904), (222, 405, 344, 860))  # hai người đứng trọn trong ảnh mẫu của Ultralytics


@pytest.fixture(scope="module")
def detector():
    found = Detector()
    found.warmup((FRAME_H, FRAME_W))
    return found


@pytest.fixture(scope="module")
def people():
    photo = cv2.imdecode(np.fromfile(Path(ultralytics.__file__).parent / "assets" / "bus.jpg", np.uint8), cv2.IMREAD_COLOR)
    cut = []
    for x1, y1, x2, y2 in BOXES:
        mask = np.zeros(photo.shape[:2], np.uint8)
        cv2.setRNGSeed(0)
        cv2.grabCut(photo, mask, (x1, y1, x2 - x1, y2 - y1), np.zeros((1, 65)), np.zeros((1, 65)), 6,
                    cv2.GC_INIT_WITH_RECT)
        _, parts, stats, _ = cv2.connectedComponentsWithStats(np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8))
        body = parts == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        rows, cols = np.flatnonzero(body.any(1)), np.flatnonzero(body.any(0))
        area = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        cut.append((photo[area], body[area].astype(np.float32)))
    return cut


def put(image, person, foot, height):
    """Dán người lên hình, chân đúng chỗ tới phần lẻ của pixel, tự cắt ở mép khung."""
    color, alpha = person
    w, h = max(2, round(color.shape[1] * height / color.shape[0])), max(2, round(height))
    x, y = foot[0] - w / 2, foot[1] - h
    left, top = int(np.floor(x)), int(np.floor(y))
    shift = np.float32([[1, 0, x - left], [0, 1, y - top]])
    color, alpha = (cv2.warpAffine(cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA), shift, (w + 1, h + 1))
                    for a in (color, alpha))
    x1, y1, x2, y2 = max(left, 0), max(top, 0), min(left + w + 1, FRAME_W), min(top + h + 1, FRAME_H)
    if x1 < x2 and y1 < y2:
        part = np.s_[y1 - top:y2 - top, x1 - left:x2 - left]
        view, a = image[y1:y2, x1:x2], alpha[part][..., None]
        view[:] = view * (1 - a) + color[part] * a


def first_alarm(detector, people, name, seed):
    rng = np.random.default_rng(seed)
    world = simulate(name, 1, 30, rng)
    while world.scenario.hit and not seen_in_time(world, 0):
        world = simulate(name, 1, 30, rng)
    ground = virtual_camera(*world.scenario.camera, FRAME_W, FRAME_H)
    floor = cv2.add(_floor_image(ground), rng.integers(0, 14, (FRAME_H, FRAME_W, 3), np.uint8))
    settings, tracker, engine = Settings(), MotionTracker(), RiskEngine()
    detector.reset()
    for k, t in enumerate(world.t):
        image = floor.copy()
        for i in np.argsort(-world.floor[k, 0, :, 1]):  # người ở gần che người ở xa
            put(image, people[i], world.feet[k, 0, i], world.heights[k, 0, i])
        tracks = tracker.step(detector.detect(image, ("person",), t), ground, t, settings.d_safe_m)
        predictions = KalmanPredictor().predict(tracks, 3.0, STEP_S)
        if engine.step(tracks, predictions, settings, t, 1 / 30)[1]:
            return t
    return None


@pytest.mark.parametrize("name", ["cat_mat", "nguoi_dung"])
def test_real_people_are_warned_in_time(detector, people, name):
    alarm = first_alarm(detector, people, name, seed=1)
    assert alarm is not None and SCENARIOS[name].hit - alarm >= 1.0


@pytest.mark.parametrize("seed", [7, 11])
def test_real_people_walking_together_stay_silent(detector, people, seed):
    """Hai lượt này từng báo giả: YOLO chỉ thấy thân trên của người bị che nên tưởng họ ở xa rồi lao tới."""
    assert first_alarm(detector, people, "song_song", seed) is None
