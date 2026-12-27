"""Làm nét hình để người xem nhìn rõ. YOLO vẫn nhận hình gốc: đo thử thì hình đã làm nét bị sót nhiều hơn một chút."""
from functools import lru_cache

import cv2
import numpy as np

NOISE = 2    # mức xám: chi tiết mờ hơn chừng này là hạt nhiễu hoặc vết nén, làm nét chỉ tổ bẩn hình
HALO = 8     # mức xám được vượt quá điểm lân cận, nhiều hơn thì viền có quầng sáng


@lru_cache(maxsize=8)
def _gain(amount: float) -> tuple[np.ndarray, np.ndarray]:
    """Bảng tra phần cộng thêm và phần trừ bớt, theo chi tiết đã dời 128 để vừa kiểu uint8."""
    detail = np.arange(256) - 128.0
    boost = np.sign(detail) * np.maximum(np.abs(detail) - NOISE, 0) * amount
    return np.clip(boost, 0, 255).astype(np.uint8), np.clip(-boost, 0, 255).astype(np.uint8)


def sharpen(image: np.ndarray, amount: float):
    """Tăng tương phản quanh các cạnh, chỉ trên độ sáng để không lệch màu. Ghi đè lên image cho nhanh."""
    more, less = _gain(amount)
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detail = cv2.addWeighted(y, 1, cv2.GaussianBlur(y, (5, 5), 0), -1, 128)
    target = cv2.subtract(cv2.add(y, cv2.LUT(detail, more)), cv2.LUT(detail, less))
    around = np.ones((3, 3), np.uint8)
    target = cv2.min(target, cv2.add(cv2.dilate(y, around), HALO))
    target = cv2.max(target, cv2.subtract(cv2.erode(y, around), HALO))
    change = cv2.cvtColor(cv2.subtract(target, y), cv2.COLOR_GRAY2BGR)
    cv2.add(image, change, dst=image)
    cv2.cvtColor(cv2.subtract(y, target), cv2.COLOR_GRAY2BGR, dst=change)
    cv2.subtract(image, change, dst=image)
