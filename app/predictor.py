"""Dự đoán đường đi. Thay bằng LSTM hay Social-STGCNN chỉ cần một lớp có cùng hàm predict()."""
import importlib
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from .contracts import Prediction, TrackState
from .ground import largest_eig


class TrajectoryPredictor(Protocol):
    name: str

    def predict(self, tracks: Sequence[TrackState], horizon_s: float, step_s: float) -> dict[int, Prediction]:
        """Nhận mọi track cùng lúc, vì các mô hình "social" cần biết ai đang ở gần ai."""


class KalmanPredictor:
    name = "kalman"

    def predict(self, tracks: Sequence[TrackState], horizon_s: float, step_s: float) -> dict[int, Prediction]:
        times = np.arange(round(horizon_s / step_s) + 1) * step_s
        t = times[:, None, None]
        out = {}
        for track in tracks:
            pos, cross, vel = track.P[:2, :2], track.P[:2, 2:], track.P[2:, 2:]
            spread = pos + t * (cross + cross.T) + t ** 2 * vel + track.info.q * t ** 3 / 3 * np.eye(2)
            out[track.id] = Prediction(times, track.x[:2] + times[:, None] * track.x[2:], np.sqrt(largest_eig(spread)))
        return out


def load_predictor(spec: str) -> TrajectoryPredictor:
    """"kalman", hoặc "ten_file:TenLop" với ten_file.py đặt ở thư mục gốc của dự án."""
    if spec == KalmanPredictor.name:
        return KalmanPredictor()
    module, _, cls = spec.partition(":")
    return getattr(importlib.import_module(module), cls)()
