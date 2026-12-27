"""N1–N5: chạy đúng mã của phần mềm trên hàng nghìn lượt mô phỏng, ở cả 30 và 10 khung/giây."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from app.ground import virtual_camera
from app.motion import MotionTracker, Track
from app.predictor import KalmanPredictor
from app.risk import RiskEngine
from app.settings import STEP_S, Settings
from app.simulation import FRAME_H, FRAME_W, SCENARIOS, simulate
from app.sources import FrameClock

TRIALS, CHUNK = 300, 50
MUST_WARN = [name for name, s in SCENARIOS.items() if s.hit]
MUST_BE_SILENT = [name for name, s in SCENARIOS.items() if not s.hit]


def seen_in_time(world, trial):
    """Cả hai vật cùng nằm trong khung từ ≥ 2 giây trước va chạm. Trễ hơn thì không hệ thống nào báo kịp 1 giây."""
    start = np.searchsorted(world.t, world.scenario.hit - 2.0)
    return all(len([d for d in world.detections(k, trial) if not d.truncated]) == 2
               for k in range(start, np.searchsorted(world.t, world.scenario.hit - 1.0)))


def replay(world, trial, clock=None, picked=None):
    """Cho một lượt chạy qua bám → dự đoán → nguy cơ. Trả về (giây báo đầu tiên, TTC lúc đó) hoặc None."""
    settings = Settings()
    ground = virtual_camera(*world.scenario.camera, FRAME_W, FRAME_H)
    tracker, engine = MotionTracker(), RiskEngine()
    clock = world.t if clock is None else clock
    horizon = max(settings.horizon_s, settings.t_warn_s + 0.5)
    last = None
    for n, k in enumerate(range(len(world.t)) if picked is None else picked):
        t = clock[k]
        tracks = tracker.step(world.detections(k, trial), ground, t, settings.d_safe_m)
        predictions = KalmanPredictor().predict(tracks, horizon, STEP_S)
        pairs, _ = engine.step(tracks, predictions, settings, t, min(max(t - last, 1 / 120), 0.5) if n else 1 / 30)
        last = t
        if pairs:
            return world.t[k], pairs[0].ttc
    return None


def job(args):
    name, fps, seed = args
    world = simulate(name, CHUNK, fps, np.random.default_rng(seed))
    trials = [trial for trial in range(CHUNK) if not world.scenario.hit or seen_in_time(world, trial)]
    return name, fps, [replay(world, trial) for trial in trials]


@pytest.fixture(scope="session")
def results():
    jobs = [(name, fps, seed) for name in SCENARIOS for fps in (30, 10) for seed in range(TRIALS // CHUNK)]
    out = {}
    with ProcessPoolExecutor(12) as pool:
        for name, fps, runs in pool.map(job, jobs):
            out.setdefault((name, fps), []).extend(runs)
    return out


@pytest.mark.parametrize("fps", [30, 10])
@pytest.mark.parametrize("name", MUST_WARN)
def test_warns_before_collision(results, name, fps):
    hit, runs = SCENARIOS[name].hit, results[name, fps]
    alarms = np.array([r for r in runs if r])
    lead = hit - alarms[:, 0]
    caught = (lead >= 1.0).sum() / len(runs)
    ttc_error = np.median(np.abs(alarms[:, 1] - lead))
    print(f"\n{name:12} {fps} fps: {len(runs)} lượt, báo trước ≥1s {caught:.1%}, trung vị {np.median(lead):.2f}s, "
          f"sai TTC {ttc_error:.2f}s")
    assert len(runs) >= TRIALS / 3
    assert caught >= 0.97                                                              # N1
    assert np.median(lead) >= (1.8 if name in ("cat_mat", "nguoi_dung") else 1.5)      # N2
    assert ttc_error <= 0.35                                                           # N4


@pytest.mark.parametrize("fps", [30, 10])
@pytest.mark.parametrize("name", MUST_BE_SILENT)
def test_stays_silent(results, name, fps):
    runs = results[name, fps]
    false_alarms = sum(r is not None for r in runs) / len(runs)
    print(f"\n{name:12} {fps} fps: báo giả {false_alarms:.1%}")
    assert false_alarms <= (0.05 if name == "song_song" else 0.02)                     # N3


# --- N5: Wi-Fi khựng 120–300 ms mỗi 1–2,5 giây ---------------------------------------------------------------------

def stalled_wifi(t, rng):
    """Mốc thời gian phần mềm gán cho từng khung, và những khung nó kịp xử lý (khung mới nhất mỗi 20 ms)."""
    lead_in = 90  # camera đã chạy 3 giây trước khi cảnh bắt đầu
    sent = np.arange(-lead_in, len(t)) / 30
    arrival, at = sent.copy(), sent[0]
    while (at := at + rng.uniform(1.0, 2.5)) < sent[-1]:
        until = at + rng.uniform(0.12, 0.3)
        stuck = (sent >= at) & (sent < until)
        arrival[stuck] = until + 0.001 * np.arange(stuck.sum())
    clock = FrameClock()
    stamps = np.array([clock.tick(a) for a in arrival])
    picked, now = [], 0.0
    while len(picked) == 0 or picked[-1] < len(t) - 1:
        newest = int(np.searchsorted(arrival, now, side="right")) - 1 - lead_in
        if newest >= 0 and (not picked or newest > picked[-1]):
            picked.append(newest)
        now += 0.02
    return stamps[lead_in:], picked


def stalled_job(args):
    name, seed = args
    rng = np.random.default_rng(seed)
    world = simulate(name, CHUNK, 30, rng)
    restarts = 0
    restart = Track.restart

    def counted(self, *a):
        nonlocal restarts
        restarts += 1
        restart(self, *a)
    Track.restart = counted
    try:
        trials = [trial for trial in range(CHUNK) if not world.scenario.hit or seen_in_time(world, trial)]
        for trial in trials:  # rẽ ngoặt đột ngột thì mạng tốt cũng khởi tạo lại, chỉ tính phần do khựng gây ra
            replay(world, trial)
        normal, restarts = restarts, 0
        runs = [replay(world, trial, *stalled_wifi(world.t, rng)) for trial in trials]
    finally:
        Track.restart = restart
    return name, runs, restarts - normal


def test_stalling_wifi():
    names = [n for n in MUST_WARN if n != "xe_cat_nhau"] + ["song_song"]
    results = {name: ([], []) for name in names}
    with ProcessPoolExecutor(12) as pool:
        for name, runs, restarts in pool.map(stalled_job, [(n, 100 + seed) for n in names for seed in range(4)]):
            results[name][0].extend(runs)
            results[name][1].append(restarts)
    for name, (runs, restarts) in results.items():
        hit = SCENARIOS[name].hit
        warned = sum(r is not None and (hit is None or hit - r[0] >= 1.0) for r in runs) / len(runs)
        extra = sum(restarts) / len(runs) / 2
        print(f"\n{name:12} báo {warned:.1%}, khởi tạo lại thêm {extra:.3f} lần/track", end="")
        assert warned >= 0.97 if hit else warned <= 0.05
        assert extra <= 0.05
