"""Làm nét chỉ được đổi hình hiển thị, không bẩn hình và không chạm vào hình đưa cho YOLO."""
import cv2
import numpy as np
import pytest

from app.ground import virtual_camera
from app.overlay import draw
from app.settings import Settings
from app.sharpen import HALO, sharpen


def soft_edge():
    image = np.full((80, 120, 3), (60, 70, 80), np.uint8)
    image[:, 60:] = (160, 170, 180)
    return cv2.GaussianBlur(image, (0, 0), 1.5)


def contrast(image):
    """Chênh sáng giữa hai bên cạnh, cách nhau 4 px: cạnh càng nét thì càng lớn."""
    return int(image[40, 61, 1]) - int(image[40, 57, 1])


def test_edges_get_crisper_with_level_and_without_halo():
    before = soft_edge()
    found = [contrast(before)]
    for level in (0.5, 1.5, 3.0):
        after = before.copy()
        sharpen(after, level)
        found.append(contrast(after))
        assert after.min() >= before.min() - HALO - 1 and after.max() <= before.max() + HALO + 1
        change = after.astype(int) - before
        assert np.abs(change - change[..., :1]).max() == 0, "chỉ đổi độ sáng, không lệch màu"
    assert all(a < b for a, b in zip(found, found[1:])), found


def test_faint_grain_is_left_alone():
    rng = np.random.default_rng(0)
    before = (120 + rng.integers(-1, 2, (80, 120, 1)) * np.ones(3)).astype(np.uint8)
    after = before.copy()
    sharpen(after, 3.0)
    assert np.array_equal(after, before)


def test_black_and_white_do_not_wrap_around():
    image = np.zeros((40, 40, 3), np.uint8)
    image[:, 20:] = 255
    sharpen(image, 3.0)
    assert (image[:, :20] <= HALO).all() and (image[:, 20:] >= 255 - HALO).all()


@pytest.mark.parametrize("size", [(720, 1280), (1080, 1920)])  # cả khi khung vẽ là bản sao lẫn bản thu nhỏ
def test_only_the_drawn_copy_is_sharpened(size):
    rng = np.random.default_rng(1)
    frame = cv2.GaussianBlur(rng.integers(0, 255, (*size, 3), np.uint8), (0, 0), 1)
    original, ground = frame.copy(), virtual_camera(2.0, 22.0, size[1], size[0])
    plain, crisp = (draw(frame, ground, [], [], {}, [], Settings(sharpen_on=on)) for on in (False, True))
    assert np.array_equal(frame, original), "YOLO và việc so ảnh sàn cần hình gốc"
    assert not np.array_equal(plain, crisp)
