"""Thời gian tới va chạm (TTC) của mọi cặp đối tượng và quyết định khi nào báo động."""
from dataclasses import dataclass, replace

import numpy as np

from .contracts import Event, Prediction, RiskPair, TrackState
from .settings import (CLOSING_MIN, HIDDEN_SHARE, HOLD_HIDDEN_S, HOLD_MAX_S, HOLD_ON_S, LOST_ALARM_S, MERGE_DIST_M,
                       MIN_DANGER_FRAMES, Settings)


def closest_approach(pa: np.ndarray, pb: np.ndarray, times: np.ndarray):
    """Lúc hai đường gấp khúc gần nhau nhất. pa, pb: (M, K, 2). Trả về t, khoảng cách, điểm giữa của từng cặp.

    Tính trên từng đoạn chứ không dùng công thức đường thẳng, để thay mô hình dự đoán khác mà không phải sửa ở đây.
    """
    gap = pa - pb
    span = np.diff(times)
    closing = np.diff(gap, axis=1) / span[:, None]
    start = gap[:, :-1]
    tau = np.clip(-(start * closing).sum(-1) / ((closing ** 2).sum(-1) + 1e-12), 0, span)
    dist = np.linalg.norm(start + closing * tau[..., None], axis=-1)
    m = np.arange(len(gap))
    k = dist.argmin(axis=1)
    part = (tau[m, k] / span[k])[:, None]
    middle = (pa + pb) / 2
    return times[k] + tau[m, k], dist[m, k], middle[m, k] * (1 - part) + middle[m, k + 1] * part


def hidden_share(a: TrackState, b: TrackState) -> float:
    """Phần hộp của người ở xa bị người ở gần che (0 đến 1). Hai người đi cạnh nhau: khi chân người sau lộ dần ra,
    đáy hộp tụt xuống và trông như đang lao vào người trước."""
    if a.cls != "person" or b.cls != "person" or a.box[3] == b.box[3]:
        return 0.0
    near, far = (a.box, b.box) if a.box[3] > b.box[3] else (b.box, a.box)
    x1, y1, x2, y2 = far
    covered = max(0.0, min(x2, near[2]) - max(x1, near[0])) * max(0.0, y2 - max(y1, near[1]))
    return covered / max((x2 - x1) * (y2 - y1), 1.0)


@dataclass
class _PairState:
    held_s: float = 0.0        # tích luỹ thời gian nguy hiểm
    need_s: float = HOLD_ON_S  # phải tích luỹ tới chừng này mới hú
    frames: int = 0
    active: bool = False
    checked_at: float = 0.0    # lần cuối cả hai đối tượng đủ tin cậy để tính
    last: RiskPair | None = None


class RiskEngine:
    def __init__(self):
        self.reset()

    def reset(self):
        self._pairs: dict[tuple[int, int], _PairState] = {}
        self._recent: list[tuple[float, RiskPair, list[str]]] = []  # sự kiện còn trong cooldown

    def step(self, tracks: list[TrackState], predictions: dict[int, Prediction], settings: Settings, t: float,
             dt: float) -> tuple[list[RiskPair], list[Event]]:
        """Trả về các cặp đang báo động và những sự kiện mới (đã lọc cooldown) cần hú còi, lưu clip."""
        by_id = {track.id: track for track in tracks}
        ready = [track for track in tracks if track.usable and track.id in predictions]
        i, j = np.triu_indices(len(ready), 1)
        checked = set()
        events = []
        if len(i):
            paths = np.stack([predictions[track.id].mean for track in ready])
            times = predictions[ready[0].id].times
            ttc, dcpa, point = closest_approach(paths[i], paths[j], times)
            x = np.stack([track.x for track in ready])
            gap = x[i, :2] - x[j, :2]
            closing = -(gap * (x[i, 2:] - x[j, 2:])).sum(-1) / (np.linalg.norm(gap, axis=-1) + 1e-9)
            extra = np.array([track.info.extra for track in ready])
            still = np.array([track.still for track in ready])
            danger = (~(still[i] & still[j]) & (ttc > 0) & (ttc <= settings.t_warn_s)
                      & (dcpa <= settings.d_safe_m + extra[i] + extra[j]) & (closing >= CLOSING_MIN))
            for n in range(len(i)):
                a, b = sorted((ready[i[n]].id, ready[j[n]].id))
                checked.add((a, b))
                state = self._pairs.get((a, b))
                if state is None:
                    if not danger[n]:
                        continue
                    state = self._pairs[a, b] = _PairState()
                # Chỉ khi cả hai cùng chiều: người đi tới người đang đứng cũng che nhau, đợi thêm là báo trễ.
                together = x[i[n], 2:] @ x[j[n], 2:] > 0
                hidden = together and hidden_share(ready[i[n]], ready[j[n]]) >= HIDDEN_SHARE
                state.need_s = HOLD_HIDDEN_S if hidden else HOLD_ON_S
                state.checked_at = t
                state.last = RiskPair(a, b, float(ttc[n]), float(dcpa[n]), tuple(map(float, point[n])), True)
                if self._accumulate(state, bool(danger[n]), dt) and (event := self._event(state.last, by_id, settings, t)):
                    events.append(event)

        active = []
        for key, state in list(self._pairs.items()):
            if key not in checked:
                if not state.active:
                    self._accumulate(state, False, dt)
                elif t - state.checked_at > LOST_ALARM_S:  # trước đó thì đếm ngược tiếp theo dự đoán cũ, đừng im bặt
                    state.held_s = 0.0
            if state.held_s <= 0:
                del self._pairs[key]
            elif state.active:
                active.append(replace(state.last, ttc=max(0.0, state.last.ttc - (t - state.checked_at))))
        return active, events

    @staticmethod
    def _accumulate(state: _PairState, danger: bool, dt: float) -> bool:
        """Trả về True đúng lúc cặp này chuyển sang báo động."""
        state.held_s = min(max(state.held_s + (dt if danger else -2 * dt), 0.0),
                           HOLD_MAX_S if state.active else HOLD_HIDDEN_S)
        state.frames = state.frames + danger if state.held_s > 0 else 0
        before = state.active
        state.active = state.held_s > 0 and (before or (danger and state.held_s >= state.need_s - 1e-9
                                                        and state.frames >= MIN_DANGER_FRAMES))
        return state.active and not before

    def _event(self, pair: RiskPair, by_id: dict[int, TrackState], settings: Settings, t: float) -> Event | None:
        """None nếu vẫn là chuyện vừa báo: cùng cặp ID, hoặc cùng loại đối tượng tại cùng một chỗ."""
        labels = tuple(f"{by_id[n].info.label} #{n}" for n in (pair.a, pair.b))
        kinds = sorted(by_id[n].cls for n in (pair.a, pair.b))
        self._recent = [r for r in self._recent if t - r[0] < settings.cooldown_s]
        for _, old_pair, old_kinds in self._recent:
            same_place = np.hypot(pair.point[0] - old_pair.point[0], pair.point[1] - old_pair.point[1]) < MERGE_DIST_M
            if (pair.a, pair.b) == (old_pair.a, old_pair.b) or (kinds == old_kinds and same_place):
                return None
        self._recent.append((t, pair, kinds))
        return Event(pair, labels)
