"""Kalman: chống nhảy ID, nối ID bị đứt (N8), đứng yên, chân ngoài khung, đuôi lịch sử đều."""
import numpy as np
import pytest

from app.contracts import Detection
from app.ground import virtual_camera
from app.motion import MotionTracker

GROUND = virtual_camera(2.2, 30, 1280, 720)


def person(x, y, raw_id=1, noise=(0, 0), **kw):
    u, v = GROUND.to_image(np.array([[x, y]]))[0][0] + noise
    return Detection(raw_id, "person", (u - 40, v - 220, u + 40, v), 0.9, **kw)


def walk(tracker, start, stop, fps=30, raw_id=1, speed=1.2):
    states = []
    for t in np.arange(round(start * fps), round(stop * fps)) / fps:
        states = tracker.step([person(-2 + speed * t, 5, raw_id)], GROUND, t, 0.8)
    return states


def test_velocity_is_learned():
    state, = walk(MotionTracker(), 0, 1.5)
    assert state.x[2] == pytest.approx(1.2, abs=0.1) and abs(state.x[3]) < 0.1
    assert state.usable and not state.still


def test_id_jump_does_not_create_speed():
    tracker = MotionTracker()
    walk(tracker, 0, 1.5)
    for k in range(45, 75):
        state, = tracker.step([person(2.0, 4.0)], GROUND, k / 30, 0.8)  # cùng ID nhưng nhảy hơn 2 m
        assert np.hypot(*state.x[2:]) < 1.4
    assert state.still and state.x[:2] == pytest.approx([2.0, 4.0], abs=0.05)
    assert state.age_s < 0.8                                             # đã bắt đầu lại, không giữ tuổi cũ


def test_new_id_after_gap_inherits_track():
    tracker = MotionTracker()
    before, = walk(tracker, 0, 1.5)
    for k in range(45, 57):
        gone, = tracker.step([], GROUND, k / 30, 0.8)                    # khuất 0,4 giây
        assert gone.lost
    after, = tracker.step([person(-2 + 1.2 * 57 / 30, 5, raw_id=9)], GROUND, 57 / 30, 0.8)
    assert after.id == before.id and after.usable
    assert after.x[2] == pytest.approx(1.2, abs=0.15)


def test_track_disappears_after_coasting():
    tracker = MotionTracker()
    walk(tracker, 0, 1.0)
    assert tracker.step([], GROUND, 1.6, 0.8)
    assert not tracker.step([], GROUND, 1.8, 0.8)


def test_jittering_box_stays_still():
    rng = np.random.default_rng(0)
    tracker = MotionTracker()
    moving = 0
    for k in range(300):
        state, = tracker.step([person(0.5, 7, noise=rng.normal(0, 2, 2))], GROUND, k / 30, 0.8)
        moving += not state.still
    assert moving <= 3


def test_feet_outside_frame_are_ignored():
    tracker = MotionTracker()
    assert tracker.step([person(0, 3, truncated=True)], GROUND, 0, 0.8) == []
    walk(tracker, 0, 1.0)
    state, = tracker.step([person(3, 3, truncated=True)], GROUND, 1.0, 0.8)
    assert not state.usable and state.x[0] < 0


def test_carried_item_is_tracked_but_never_used_for_alarm():
    tracker = MotionTracker()
    for k in range(30):
        state, = tracker.step([person(0, 5, attached_to=4)], GROUND, k / 30, 0.8)
    assert not state.usable


def test_trail_is_evenly_sampled():
    tracker = MotionTracker()
    t, rng = 0.0, np.random.default_rng(2)
    while t < 3:
        state, = tracker.step([person(-2 + 1.2 * t, 5)], GROUND, t, 0.8)
        t += rng.uniform(0.02, 0.15)
    steps = np.diff(np.array(state.trail)[10:, 0])
    assert steps == pytest.approx(np.full(len(steps), 0.12), abs=0.03)
