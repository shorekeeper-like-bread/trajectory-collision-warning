"""TTC: công thức (N6), điều kiện báo động, cooldown, giữ báo động khi mất dấu (N8), plugin dự đoán."""
import numpy as np
import pytest

from app.contracts import TrackState
from app.predictor import KalmanPredictor, load_predictor
from app.risk import RiskEngine, closest_approach
from app.settings import STEP_S, Settings

DT = 1 / 30


def track(track_id, x, y, vx=0.0, vy=0.0, cls="person", usable=True):
    return TrackState(track_id, cls, (0, 0, 1, 1), np.array([x, y, vx, vy], float), np.eye(4) * 1e-3, 2.0,
                      vx == vy == 0, usable, False, False, None, 0.02)


def run(engine, tracks_at, start, stop, settings=Settings()):
    """tracks_at(t) → danh sách track. Trả về [(t, cặp đang báo, sự kiện mới)]."""
    out = []
    for k in range(round(start / DT), round(stop / DT)):
        tracks = tracks_at(k * DT)
        predictions = KalmanPredictor().predict(tracks, 3.0, STEP_S)
        out.append((k * DT, *engine.step(tracks, predictions, settings, k * DT, DT)))
    return out


def crossing(t, a=1, b=2):
    return [track(a, -3 + 1.2 * t, 5, 1.2), track(b, 0, 8 - 1.2 * t, 0, -1.2)]  # gặp nhau ở (0, 5) lúc 2,5 s


def test_piecewise_matches_closed_form():
    rng = np.random.default_rng(0)
    times = np.arange(51) * STEP_S
    pa, pb = rng.uniform(-5, 5, (2, 2000, 1, 2))
    va, vb = rng.uniform(-3, 3, (2, 2000, 1, 2))
    t, d, middle = closest_approach(pa + va * times[:, None], pb + vb * times[:, None], times)
    dp, dv = (pa - pb)[:, 0], (va - vb)[:, 0]
    exact = np.clip(-(dp * dv).sum(-1) / (dv ** 2).sum(-1), 0, times[-1])
    assert np.abs(t - exact).max() < 1e-6
    assert np.abs(d - np.linalg.norm(dp + dv * exact[:, None], axis=-1)).max() < 1e-6
    assert np.abs(middle - ((pa + pb)[:, 0] + (va + vb)[:, 0] * exact[:, None]) / 2).max() < 1e-6


def test_crossing_people_raise_one_event_with_countdown():
    log = run(RiskEngine(), crossing, 0, 2.4)
    events = [(t, e) for t, _, new in log for e in new]
    assert len(events) == 1
    t, event = events[0]
    assert 0.2 < t < 0.6 and event.pair.ttc == pytest.approx(2.5 - t, abs=0.05)
    assert event.pair.point == pytest.approx((0, 5), abs=0.05) and event.labels == ("Người #1", "Người #2")
    assert all(pairs for when, pairs, _ in log if when > t)      # báo liền mạch tới lúc va chạm


@pytest.mark.parametrize("tracks", [
    lambda t: [track(1, -3 + 1.2 * t, 5, 1.2), track(2, -3 + 1.2 * t, 5.6, 1.2)],              # đi cạnh nhau
    lambda t: [track(1, 0, 5), track(2, 0.6, 5)],                                              # đứng gần nhau
    lambda t: [track(1, 0.5 + 1.2 * t, 5, 1.2), track(2, 0, 5)],                               # đang rời xa
    lambda t: [track(1, -3 + 1.2 * t, 5, 1.2, usable=False), track(2, 0, 5)],                  # chưa đủ tin cậy
])
def test_harmless_pairs_stay_silent(tracks):
    assert not any(pairs or new for _, pairs, new in run(RiskEngine(), tracks, 0, 2))


def test_cars_need_more_room_than_people():
    def pair(cls):
        return lambda t: [track(1, -8 + 4 * t, 10, 4, cls=cls), track(2, 0, 12, cls=cls)]       # tâm cách nhau 2 m
    assert any(p for _, p, _ in run(RiskEngine(), pair("car"), 0, 2))
    assert not any(p for _, p, _ in run(RiskEngine(), pair("person"), 0, 2))


def test_one_frame_glitch_is_not_an_alarm():
    engine = RiskEngine()
    glitch = lambda t: crossing(1.0) if 0.5 < t < 0.6 else [track(1, -3, 5), track(2, 0, 8)]
    assert not any(p for _, p, _ in run(engine, glitch, 0, 1.5))


def test_alarm_survives_occlusion_then_ends():
    engine = RiskEngine()
    run(engine, crossing, 0, 1.0)
    one_left = run(engine, lambda t: crossing(t)[:1], 1.0, 2.4)
    held = [(t, pairs[0].ttc) for t, pairs, _ in one_left if pairs]
    assert held[-1][0] == pytest.approx(2.0, abs=0.1)              # giữ tối đa 1 giây
    assert held[-1][1] == pytest.approx(2.5 - held[-1][0], abs=0.1)  # và vẫn đếm ngược


def test_overlapping_companions_need_longer_evidence():
    """Ảnh người thật đi cạnh nhau: chân người bị che lộ dần ra nên họ trông như lao vào người che, tới hơn 0,5 giây."""
    def companions(t):
        return [track(1, 1.2 * t, 5, 1.2, 0), track(2, 1.2 * t, 6.6 - 0.6 * t, 1.2, -0.6)]

    def first_alarm(paths, overlap):
        def people(t):
            near, far = paths(t)
            near.box, far.box = (0, 100, 100, 400), (100 - overlap, 80, 200 - overlap, 350)
            return [near, far]
        return next(t for t, _, new in run(RiskEngine(), people, 0, 2.6) if new)
    clear = first_alarm(companions, overlap=0)
    assert first_alarm(companions, overlap=60) - clear == pytest.approx(0.55, abs=0.05)
    assert first_alarm(companions, overlap=20) == clear
    assert first_alarm(crossing, overlap=60) == first_alarm(crossing, overlap=0)  # không cùng chiều thì đừng đợi thêm


def test_cooldown_by_pair_and_by_place():
    engine = RiskEngine()
    count = lambda log: sum(len(new) for _, _, new in log)
    idle = lambda t: [track(1, -3, 5), track(2, 0, 8)]
    assert count(run(engine, crossing, 0, 1)) == 1
    run(engine, idle, 1, 3)
    assert count(run(engine, lambda t: crossing(t - 3), 3, 4)) == 0          # cùng cặp, mới 3 giây
    run(engine, idle, 4, 6)
    assert count(run(engine, lambda t: crossing(t - 6, 7, 8), 6, 7)) == 0    # ID khác, cùng chỗ: vẫn là chuyện cũ
    run(engine, idle, 7, 12)
    assert count(run(engine, lambda t: crossing(t - 12), 12, 13)) == 1       # đã qua 10 giây


def test_uncertainty_grows_and_plugins_load(tmp_path, monkeypatch):
    prediction = KalmanPredictor().predict([track(1, 0, 5, 1)], 3.0, STEP_S)[1]
    assert (np.diff(prediction.sigma) > 0).all() and prediction.mean[-1] == pytest.approx([3, 5])
    (tmp_path / "mo_hinh_thu.py").write_text("class Du_doan:\n    name = 'thu'\n    def predict(self, tracks, "
                                             "horizon_s, step_s):\n        return {}\n", encoding="utf-8")
    monkeypatch.syspath_prepend(tmp_path)
    assert load_predictor("mo_hinh_thu:Du_doan").name == "thu"
    with pytest.raises(Exception):
        load_predictor("khong_co:Lop")
