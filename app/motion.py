"""Kalman trên mặt sàn: lọc rung, chặn nhảy ID, nối ID bị đứt, phân biệt đứng yên và đang đi."""
import math
from collections import deque

import numpy as np

from .contracts import Detection, TrackState
from .ground import Ground, largest_eig
from .settings import (CLASSES, COAST_S, FRESH_S, GATE, MIN_AGE_S, MIN_HITS, MOVE_OFF, MOVE_ON, REJECT_S, SIGMA_ALARM,
                       SIGMA_SHOW, STEP_S, TRAIL_S)


def inverse2(m: np.ndarray) -> np.ndarray:
    (a, b), (c, d) = m
    return np.array([[d, -b], [-c, a]]) / (a * d - b * c)


class Track:
    def __init__(self, track_id: int, det: Detection, z: np.ndarray, R: np.ndarray, t: float):
        self.id = track_id
        self.cls = det.cls
        self.trail: deque[tuple[float, float]] = deque(maxlen=round(TRAIL_S / STEP_S))
        self.restart(z, R, t)
        self.note(det, R)

    def restart(self, z: np.ndarray, R: np.ndarray, t: float):
        v0 = CLASSES[self.cls].v0
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.diag([0.0, 0.0, v0 * v0, v0 * v0])
        self.P[:2, :2] = R
        self.born = self.t = self.seen = t
        self.hits = 1
        self.rejected_s = 0.0
        self.still = True
        self.trail.clear()
        self.trail.append((float(z[0]), float(z[1])))
        self.next_sample = t + STEP_S

    def note(self, det: Detection, R: np.ndarray):
        self.cls, self.box, self.truncated, self.attached_to = det.cls, det.box, False, det.attached_to
        self.sigma_floor = float(math.sqrt(largest_eig(R)))

    def predict(self, t: float):
        self.before = self.t, self.x[0], self.x[1]
        self.dt = dt = min(max(t - self.t, 1 / 120), 0.5)
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T
        # Dạng dt³/3 cho cùng độ bất định dù một giây được chia thành bao nhiêu khung.
        q = CLASSES[self.cls].q
        for i in (0, 1):
            self.P[i, i] += q * dt ** 3 / 3
            self.P[i + 2, i + 2] += q * dt
            self.P[i, i + 2] += q * dt ** 2 / 2
            self.P[i + 2, i] += q * dt ** 2 / 2
        self.t = t

    def distance2(self, z: np.ndarray, R: np.ndarray) -> float:
        y = z - self.x[:2]
        return float(y @ inverse2(self.P[:2, :2] + R) @ y)

    def update(self, z: np.ndarray, R: np.ndarray):
        if self.distance2(z, R) > GATE:
            self.rejected_s += self.dt
            if self.rejected_s >= REJECT_S - 1e-9:
                self.restart(z, R, self.t)
            return
        K = self.P[:, :2] @ inverse2(self.P[:2, :2] + R)
        self.x = self.x + K @ (z - self.x[:2])
        P = self.P - K @ self.P[:2, :]
        self.P = (P + P.T) / 2
        self.rejected_s = 0.0
        self.seen = self.t
        self.hits += 1

    def finish(self):
        """Gọi sau khi khung này đã xử lý xong: trạng thái đứng/đi và đuôi lịch sử."""
        speed = math.hypot(self.x[2], self.x[3])
        sigma_v = math.sqrt(largest_eig(self.P[2:, 2:]))
        self.still = speed <= max(MOVE_ON, 2 * sigma_v) if self.still else speed < max(MOVE_OFF, sigma_v)
        t0, x0, y0 = self.before
        while self.next_sample <= self.t + 1e-9:  # lấy mẫu đều 0,1 giây dù khung về không đều
            k = min(max((self.next_sample - t0) / max(self.t - t0, 1e-9), 0.0), 1.0)
            self.trail.append((float(x0 + k * (self.x[0] - x0)), float(y0 + k * (self.x[1] - y0))))
            self.next_sample += STEP_S

    def state(self, d_safe: float) -> TrackState:
        x = self.x.copy()
        if self.still:
            x[2:] = 0.0
        age = self.t - self.born
        usable = (age >= MIN_AGE_S - 1e-9 and self.hits >= MIN_HITS and self.t - self.seen <= FRESH_S + 1e-9
                  and self.sigma_floor <= SIGMA_ALARM * d_safe and not self.truncated and self.attached_to is None)
        return TrackState(self.id, self.cls, self.box, x, self.P, age, self.still, usable, self.t > self.seen,
                          self.truncated, self.attached_to, self.sigma_floor, list(self.trail))


class MotionTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self._tracks: dict[int, Track] = {}  # khoá là ID của ByteTrack; Track.id là số hiện cho người dùng
        self._next_id = 1

    def step(self, detections: list[Detection], ground: Ground, t: float, d_safe: float) -> list[TrackState]:
        present = {d.track_id for d in detections}
        for raw_id, track in list(self._tracks.items()):
            if t - track.seen > COAST_S:
                del self._tracks[raw_id]
            else:
                track.predict(t)
                track.truncated = False

        solid = []
        for d in detections:
            if not d.truncated:
                solid.append(d)
            elif d.track_id in self._tracks:
                self._tracks[d.track_id].truncated = True
                self._tracks[d.track_id].box = d.box
        if solid:
            zs, Rs, ok = ground.measure(np.array([d.foot for d in solid]), np.array([d.size for d in solid]))
            fresh = []
            for d, z, R, valid in zip(solid, zs, Rs, ok):
                if not valid:
                    continue
                if track := self._tracks.get(d.track_id):
                    track.note(d, R)
                    track.update(z, R)
                else:
                    fresh.append((d, z, R))
            for d, z, R in fresh:
                self._adopt(d, z, R, t, present)

        states = []
        for track in self._tracks.values():
            if track.t > track.born:
                track.finish()
            if track.sigma_floor <= SIGMA_SHOW * d_safe:
                states.append(track.state(d_safe))
        return states

    def _adopt(self, d: Detection, z: np.ndarray, R: np.ndarray, t: float, present: set[int]):
        """ID mới: nếu khớp chỗ một track vừa mất thì đó vẫn là vật cũ, thừa kế cả vận tốc lẫn báo động."""
        best = min(((track.distance2(z, R), raw_id) for raw_id, track in self._tracks.items()
                    if raw_id not in present and CLASSES[track.cls].group == d.group), default=(math.inf, None))
        if best[0] <= GATE:
            track = self._tracks.pop(best[1])
            track.note(d, R)
            track.update(z, R)
        else:
            track = Track(self._next_id, d, z, R, t)
            self._next_id += 1
        self._tracks[d.track_id] = track
