"""Phép chiếu ảnh ↔ sàn, căn 4 điểm (N7), tự đoán góc máy, phát hiện máy bị dịch."""
from itertools import permutations

import cv2
import numpy as np
import pytest

from app import ground
from app.contracts import Detection
from app.ground import CameraEstimator, calibrate, load_calibration, save_calibration, virtual_camera
from app.simulation import _pixel_height

W, H = 1280, 720
CAMERA = virtual_camera(2.2, 30, W, H)


def corners_of(size, near=2.6):
    s = size / 2
    return CAMERA.to_image(np.array([[-s, near], [s, near], [s, near + size], [-s, near + size]]))[0]


def test_any_click_order_gives_same_result():
    points = corners_of(2.0)
    all_h = [calibrate(list(order), 2.0, 2.0, W, H)[0].H for order in permutations(points)]
    assert len(all_h) == 24
    assert all(np.array_equal(h, all_h[0]) for h in all_h)


def test_calibration_measures_real_metres():
    g, _, error = calibrate(corners_of(2.0), 2.0, 2.0, W, H)
    truth = np.array([[-0.5, 3.0], [1.5, 7.0]])
    xy, _, ok = g.measure(CAMERA.to_image(truth)[0], np.zeros(2))
    assert ok.all()
    assert np.linalg.norm(xy[1] - xy[0]) == pytest.approx(np.linalg.norm(truth[1] - truth[0]), abs=0.01)
    assert error < 0.3 < calibrate(corners_of(0.6), 0.6, 0.6, W, H)[2] * 10


def test_error_estimate_grows_when_square_is_small():
    errors = [calibrate(corners_of(s), s, s, W, H)[2] / s for s in (0.6, 1.2, 2.0)]
    assert errors[0] > errors[1] > errors[2]


@pytest.mark.parametrize("points", [
    [(100, 100), (200, 200), (300, 300), (400, 400)],       # thẳng hàng
    [(100, 600), (900, 600), (500, 100), (500, 450)],       # một điểm lọt vào trong
    [(600, 400), (640, 400), (640, 430), (600, 430)],       # quá nhỏ
    [(100, 600), (100, 600), (900, 600), (500, 100)],       # hai điểm trùng nhau
])
def test_bad_corners_are_rejected(points):
    with pytest.raises(ValueError):
        calibrate(points, 2.0, 2.0, W, H)


def test_points_above_horizon_never_become_coordinates():
    g = virtual_camera(2.2, 10, W, H)                       # đường chân trời nằm trong khung
    v = np.linspace(0, H, 2000)
    xy, R, ok = g.measure(np.stack([np.full_like(v, 640), v], -1), np.full_like(v, 100))
    assert not ok[0] and ok[-1]
    assert np.isfinite(xy).all() and np.isfinite(R).all()
    assert (xy[ok, 1] > 0).all()


def test_noise_matches_numeric_derivative():
    foot = np.array([[700.0, 300.0]])
    _, R, _ = CAMERA.measure(foot, np.zeros(1))
    step = 1e-3
    J = np.stack([(CAMERA.measure(foot + d, np.zeros(1))[0] - CAMERA.measure(foot - d, np.zeros(1))[0])[0] / (2 * step)
                  for d in (np.array([step, 0]), np.array([0, step]))], -1)
    assert np.allclose(R[0], 4 * J @ J.T, rtol=1e-5)


def test_round_trip_and_view_polygon():
    xy = np.array([[0.5, 4.0], [-1.0, 8.0]])
    assert np.allclose(CAMERA.measure(CAMERA.to_image(xy)[0], np.zeros(2))[0], xy)
    assert not CAMERA.to_image(np.array([[0.0, -5.0]]))[1][0]  # sau lưng máy
    polygon = np.array(CAMERA.view_polygon(W, H, 0.4))
    assert 1.5 < polygon[:, 1].min() < 3 and 8 < polygon[:, 1].max() < 14


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    folder = tmp_path / "cấu hình có dấu"                   # cv2.imread/imwrite hỏng im lặng ở thư mục kiểu này
    monkeypatch.setattr(ground, "CONFIG", folder)
    return folder


def textured(dx=0):
    rng = np.random.default_rng(3)
    big = cv2.resize(rng.integers(0, 255, (90, 200, 3), np.uint8), (1600, 720), interpolation=cv2.INTER_CUBIC)
    return big[:, 160 + dx:160 + dx + W].copy()


def test_calibration_is_saved_scaled_and_checked(config_dir):
    points = corners_of(2.0)
    save_calibration("cam", points, 2.0, 2.0, textured())
    assert load_calibration("khác", W, H) is None
    g, drift = load_calibration("cam", W, H)
    half, _ = load_calibration("cam", W // 2, H // 2)
    foot = np.array([[700.0, 400.0]])
    assert np.allclose(g.measure(foot, np.zeros(1))[0], half.measure(foot / 2, np.zeros(1))[0], atol=1e-6)
    with pytest.raises(ValueError):
        load_calibration("cam", H, W)                       # điện thoại xoay dọc
    assert drift.shift(textured()) < 0.005
    assert drift.shift(textured(64)) == pytest.approx(64 / W, abs=0.005)
    assert drift.shift(np.full((H, W, 3), 90, np.uint8)) is None


@pytest.mark.parametrize("camera", [(1.6, 15.0), (3.0, 25.0)])
def test_camera_is_estimated_from_people(camera):
    rng = np.random.default_rng(1)
    g = virtual_camera(*camera, W, H)
    estimator, result = CameraEstimator(W, H), None
    for k in range(400):
        xy = np.array([[rng.uniform(-1.5, 1.5), rng.uniform(3, 9)]])
        (u, v), h = g.to_image(xy)[0][0], _pixel_height(xy, 1.65, *camera)[0]
        h *= rng.normal(1, 0.02)
        result = estimator.add(k * 0.25, [Detection(1, "person", (u - 0.18 * h, v - h, u + 0.18 * h, v), 0.9)]) or result
    assert estimator.done == 3
    guess = virtual_camera(*result, W, H)
    real = np.array([[0, 4.0], [0, 6.0]])
    seen = guess.measure(g.to_image(real)[0], np.zeros(2))[0]
    assert np.linalg.norm(seen[1] - seen[0]) / 2.0 == pytest.approx(1.0, abs=0.2)
