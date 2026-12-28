"""N15: clip H.264 dài đúng 10 giây, ghi được trong thư mục có dấu; nhật ký chịu được dòng hỏng."""
import os
import re
import subprocess
import threading
import time
from collections import namedtuple

import cv2
import imageio_ffmpeg
import numpy as np
import pytest

from app import recorder as module
from app.contracts import Event, RiskPair
from app.recorder import Recorder

EVENT = Event(RiskPair(7, 9, 1.5, 0.3, (1.0, 4.0), True), ("Người #7", "Bóng #9"))


def jpeg(k):
    image = np.full((721, 1281, 3), 40 + k % 200, np.uint8)  # cạnh lẻ, H.264 không nhận nếu không chỉnh
    return cv2.imencode(".jpg", image)[1].tobytes()


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "cảnh báo"


def feed(recorder, start, stop, fps=24):
    for k in range(int(start * fps), int(stop * fps)):
        recorder.push(k / fps, jpeg(k))


def test_clip_is_ten_seconds_h264(folder):
    recorder = Recorder(folder)
    feed(recorder, 0, 8)
    first = recorder.trigger(EVENT, 8.0, "Mô phỏng", "quick", save=True)
    assert recorder.alerts()["items"][0]["clip_status"] == "saving"
    feed(recorder, 8, 10)
    second = recorder.trigger(EVENT, 10.0, "Mô phỏng", "quick", save=True)
    feed(recorder, 10, 14)
    recorder.close()
    assert first != second and recorder.clip_path(first) == recorder.clip_path(second), "đang ghi thì gộp chung clip"
    info = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(recorder.clip_path(first))], capture_output=True,
                          text=True, encoding="utf-8", errors="replace").stderr
    assert "h264" in info and "yuv420p" in info
    minutes, seconds = re.search(r"Duration: 00:(\d+):([\d.]+)", info).groups()
    assert int(minutes) == 0 and 9.5 <= float(seconds) <= 10.5
    assert not list(folder.glob("*.part*"))


def test_early_event_and_source_change_still_save(folder):
    recorder = Recorder(folder)
    feed(recorder, 0, 1)
    event_id = recorder.trigger(EVENT, 1.0, "Mô phỏng", "quick", save=True)
    feed(recorder, 1, 2)
    recorder.flush()
    recorder.close()
    assert recorder.clip_path(event_id).stat().st_size > 1000


def test_log_survives_restart_and_damage(folder):
    recorder = Recorder(folder)
    recorder.trigger(EVENT, 0.0, "a", "quick", save=False)
    feed(recorder, 0, 0.2)
    kept = recorder.trigger(EVENT, 0.2, "a", "quick", save=True)
    recorder.close()
    with (folder / "index.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"id": "do dang')
    again = Recorder(folder)
    newer = again.trigger(EVENT, 0.0, "b", "quick", save=False)
    assert [e["id"] for e in again.alerts()["items"]] == [kept] and newer != kept
    feed(again, 0, 0.2)
    again.trigger(EVENT, 0.2, "b", "quick", save=True)
    again.close()
    assert len(Recorder(folder).alerts()["items"]) == 2


def test_full_disk_keeps_log_but_skips_clip(folder, monkeypatch):
    recorder = Recorder(folder)
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(module.shutil, "disk_usage", lambda _: usage(1, 1, 5))
    feed(recorder, 0, 0.2)
    recorder.trigger(EVENT, 0.2, "a", "quick", save=True)
    assert recorder.disk_full and recorder.alerts()["items"][0]["clip_status"] == "none"
    recorder.close()


def test_log_is_readable_while_clip_is_renamed(tmp_path):
    """Clip ghi xong thì đổi tên từ .part.mp4 sang .mp4. Đọc nhật ký đúng lúc đó từng làm /api/alerts trả lỗi 500."""
    recorder = Recorder(tmp_path)
    part, done, stop = tmp_path / "a.part.mp4", tmp_path / "a.mp4", threading.Event()
    part.write_bytes(b"x" * 100_000)

    def rename():
        while not stop.is_set():
            os.replace(part, done)
            os.replace(done, part)

    thread = threading.Thread(target=rename)
    thread.start()
    try:
        end = time.monotonic() + 2
        while time.monotonic() < end:
            recorder.alerts()
    finally:
        stop.set()
        thread.join()
        recorder.close()
