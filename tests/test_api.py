"""N11 (đổi nguồn liên tục), N12 (trang web lạ), và mọi API chạy trên server thật ở một cổng tạm."""
import ctypes
import json
import os
import socket
import threading
import time

import httpx
import numpy as np
import psutil
import pytest
import uvicorn
from fake_camera import FakeCamera
from test_sources import make_video
from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect

from app import ground, server, settings, sources
from app import pipeline as pipeline_module
from app.pipeline import Pipeline
from app.recorder import Recorder
from app.settings import Settings


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """Server thật, nhưng cài đặt, video và clip nằm trong thư mục tạm để không đụng dữ liệu người dùng."""
    import app.detector  # noqa: F401  nạp trước khi đổi CONFIG, vì nó cần bytetrack.yaml thật
    folder = tmp_path_factory.mktemp("dữ liệu")
    patch = pytest.MonkeyPatch()
    patch.setattr(settings, "CONFIG", folder / "config")
    patch.setattr(ground, "CONFIG", folder / "config")
    patch.setattr(sources, "VIDEOS", folder / "videos")
    patch.setattr(server, "VIDEOS", folder / "videos")
    beeps = []
    patch.setattr(server.siren, "sound", lambda: beeps.append(1))  # đừng để máy hú thật khi chạy test
    (folder / "videos").mkdir()
    make_video(folder / "videos" / "sân.mp4", [np.full((240, 320, 3), 90, np.uint8)] * 60)
    sock = socket.create_server(("127.0.0.1", 0))
    pipeline = Pipeline(Settings(), Recorder(folder / "alerts"))
    config = uvicorn.Config(server.create_app(pipeline), log_config=None, access_log=False, timeout_graceful_shutdown=2)
    web = uvicorn.Server(config)
    thread = threading.Thread(target=web.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    host = f"127.0.0.1:{sock.getsockname()[1]}"
    with httpx.Client(base_url=f"http://{host}", timeout=30) as client:
        client.beeps = beeps
        client.host, client.pipeline, client.folder, client.thread = host, pipeline, folder, thread
        wait_for(lambda: web.started, 10)
        yield client
    web.should_exit = True
    start = time.perf_counter()
    thread.join(10)
    patch.undo()
    assert not thread.is_alive() and time.perf_counter() - start < 6, "server phải tắt gọn"
    assert not pipeline.is_alive()


def wait_for(check, seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if value := check():
            return value
        time.sleep(0.03)
    raise AssertionError(f"Đợi {seconds}s mà chưa xảy ra")


def telemetry(site):
    return json.loads(site.pipeline.snapshot.telemetry)


def choose(site, kind, value=None):
    reply = site.post("/api/source", json={"kind": kind, "value": value})
    assert reply.status_code == 200, reply.text
    return reply


def test_simulation_alarm_and_clip(site):
    site.beeps.clear()
    choose(site, "sim")
    data = wait_for(lambda: (d := telemetry(site))["alarm"]["active"] and d, 10)
    assert data["mode"] == "metric" and len(data["pairs"]) == 1 and 0 < data["pairs"][0]["ttc"] <= 2.5
    assert sum(o["risk"] for o in data["objects"]) == 2
    event_id = data["alarm"]["event_id"]
    wait_for(lambda: site.beeps, 2)  # không mở trang nào thì máy phải tự kêu

    def status():
        return next(e["clip_status"] for e in site.get("/api/alerts").json()["items"] if e["id"] == event_id)
    assert status() == "saving"
    wait_for(lambda: status() == "ready", 60)  # ffmpeg cố ý chạy ưu tiên thấp, máy bận thì xong muộn
    part = site.get(f"/api/alerts/{event_id}/clip", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100 and part.headers["content-type"] == "video/mp4"
    assert site.get("/api/alerts/khong-co/clip").status_code == 404


@pytest.mark.parametrize("siren_on, page_answers", [(True, True), (False, False)])
def test_computer_stays_quiet_when_it_should(site, siren_on, page_answers):
    """Trang đã kêu còi, hoặc người dùng tắt còi, thì máy không kêu chồng lên."""
    site.put("/api/settings", json={"siren_on": siren_on})
    site.beeps.clear()
    try:
        with connect(f"ws://{site.host}/ws/telemetry", origin=f"http://{site.host}") as page:
            choose(site, "sim")
            deadline = time.perf_counter() + 10
            while not (alarm := json.loads(page.recv(5))["alarm"])["active"]:
                assert time.perf_counter() < deadline, "mô phỏng phải báo động"
            if page_answers:
                page.send(alarm["event_id"])
            deadline = time.perf_counter() + server.SIREN_WAIT_S + 0.5
            while time.perf_counter() < deadline:
                page.recv(5)  # trang ngừng đọc thì đóng kết nối mất 10 giây, đủ cho mô phỏng báo động lần nữa
            assert not site.beeps
    finally:
        site.post("/api/settings/reset")


def test_slow_drawing_does_not_delay_the_alarm(site, monkeypatch):
    """Báo động từng phải đợi vẽ và nén hình xong mới được gửi đi."""
    real = pipeline_module.draw

    def slow_draw(*scene):
        time.sleep(0.4)
        return real(*scene)
    monkeypatch.setattr(pipeline_module, "draw", slow_draw)
    choose(site, "sim")
    wait_for(lambda: site.pipeline.jpeg, 5)
    first = telemetry(site)["seq"]
    time.sleep(1)
    assert telemetry(site)["seq"] - first >= 10, "vẽ chậm thì dữ liệu cảnh báo vẫn phải chạy đều"
    site.post("/api/source/stop")
    time.sleep(0.6)
    assert site.pipeline.jpeg is None, "hình đang vẽ dở không được hiện lại sau khi đã dừng"


def test_many_viewers_do_not_starve_the_pipeline(site):
    """Từng có lỗi: hai tab trở lên làm luồng server quay hết một nhân, video tụt từ 30 xuống 4 khung/giây."""
    choose(site, "sim")
    stop = threading.Event()

    def watch_video():
        with httpx.stream("GET", f"http://{site.host}/api/video_feed") as feed:
            for _ in feed.iter_raw():
                if stop.is_set():
                    return

    def watch_data():
        with connect(f"ws://{site.host}/ws/telemetry") as ws:
            while not stop.is_set():
                ws.recv()

    def server_cpu():
        return next(t.user_time + t.system_time for t in psutil.Process().threads() if t.id == site.thread.native_id)

    viewers = [threading.Thread(target=f, daemon=True) for f in (watch_video, watch_data) * 3]
    for viewer in viewers:
        viewer.start()
    try:
        time.sleep(1)
        used, start = server_cpu(), time.perf_counter()
        time.sleep(3)
        share = (server_cpu() - used) / (time.perf_counter() - start)
    finally:
        stop.set()
        for viewer in viewers:
            viewer.join(5)
    assert share < 0.4, f"luồng server chiếm {share:.0%} một nhân"


def test_live_streams(site):
    choose(site, "sim")
    with site.stream("GET", "/api/video_feed") as feed:
        body = b""
        for chunk in feed.iter_raw():
            body += chunk
            if body.count(b"\xff\xd8\xff") >= 5:
                break
    assert b"--frame\r\nContent-Type: image/jpeg" in body
    with connect(f"ws://{site.host}/ws/telemetry", origin=f"http://{site.host}") as ws:
        seqs = [json.loads(ws.recv(2))["seq"] for _ in range(10)]
    assert seqs == sorted(set(seqs))


@pytest.mark.parametrize("origin", ["http://evil.example", "http://127.0.0.1:1", "null"])
def test_foreign_pages_are_rejected(site, origin):
    assert site.post("/api/source/stop", headers={"Origin": origin}).status_code == 403
    assert site.put("/api/settings", json={}, headers={"Origin": origin}).status_code == 403
    with pytest.raises(InvalidStatus):
        connect(f"ws://{site.host}/ws/telemetry", origin=origin)


def test_foreign_embeds_and_hosts_are_rejected(site):
    assert site.get("/api/snapshot", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert site.get("/api/state", headers={"Host": "evil.example"}).status_code == 400
    assert site.get("/api/health").headers["cross-origin-resource-policy"] == "same-origin"


def test_switching_sources_leaves_nothing_behind(site):
    choose(site, "sim")
    before = threading.active_count()
    for n in range(20):
        kind, value = ("file", "sân.mp4") if n % 2 == 0 else ("sim", None)
        choose(site, kind, value)
        wait_for(lambda: telemetry(site)["source"]["state"] == "live" and site.pipeline.jpeg, 5)
    assert telemetry(site)["source"]["name"] == "Mô phỏng"
    time.sleep(0.5)
    assert threading.active_count() <= before + 1  # luồng phục vụ API của uvicorn có thể thêm một


def test_file_controls(site):
    choose(site, "file", "sân.mp4")
    wait_for(lambda: telemetry(site)["t"] > 0.2, 5)
    assert site.post("/api/playback", json={"paused": True}).status_code == 200
    stopped = telemetry(site)
    time.sleep(0.6)
    later = telemetry(site)
    assert later["source"]["state"] == "paused" and later["t"] == stopped["t"] and later["seq"] > stopped["seq"]
    site.post("/api/playback", json={"paused": False, "loop": False})
    wait_for(lambda: telemetry(site)["source"]["state"] == "ended", 5)
    assert site.post("/api/source", json={"kind": "file", "value": "../x.mp4"}).status_code == 400
    site.post("/api/source/stop")
    assert telemetry(site)["source"]["state"] == "none"
    assert site.post("/api/playback", json={"paused": True}).status_code == 400
    assert site.get("/api/snapshot").status_code == 400


def test_losing_the_phone(site):
    phone = FakeCamera()
    try:
        choose(site, "url", phone.address)
        wait_for(lambda: telemetry(site)["source"]["state"] == "live", 10)
        assert stays_awake(site), "đang giám sát thì máy không được tự ngủ"
        time.sleep(0.3)
        phone.flowing.clear()
        start = time.perf_counter()
        wait_for(lambda: telemetry(site)["source"]["state"] == "reconnecting", 2)
        assert time.perf_counter() - start <= 1.0
        assert "SOURCE" in [n["code"] for n in telemetry(site)["notices"]]
        phone.flowing.set()
        wait_for(lambda: telemetry(site)["source"]["state"] == "live", 8)
    finally:
        phone.close()
        site.post("/api/source/stop")
    assert not stays_awake(site)


def test_turning_the_phone(site):
    """Xoay điện thoại giữa chừng: hình, radar và cảnh báo phải theo cỡ mới, bản căn sàn cũ không được dùng tiếp."""
    phone = FakeCamera()
    try:
        choose(site, "url", phone.address)
        wait_for(lambda: site.pipeline._shape == (360, 640) and site.pipeline.jpeg, 10)
        corners = [[200, 340], [440, 340], [380, 200], [260, 200]]
        assert site.post("/api/calibration", json={"points": corners, "width_m": 2, "depth_m": 2, "frame_w": 640,
                                                      "frame_h": 360}).status_code == 200
        wait_for(lambda: telemetry(site)["mode"] == "metric", 2)
        phone.turn()
        wait_for(lambda: site.pipeline._shape == (640, 360), 5)
        wait_for(lambda: telemetry(site)["mode"] == "quick" and telemetry(site)["source"]["state"] == "live", 2)
        assert "ASPECT" in [n["code"] for n in telemetry(site)["notices"]]
        phone.turn()
        wait_for(lambda: telemetry(site)["mode"] == "metric", 5)
        assert "ASPECT" not in [n["code"] for n in telemetry(site)["notices"]], "xoay lại rồi thì thôi nhắc"
    finally:
        phone.close()
        site.post("/api/source/stop")


def stays_awake(site):
    """Windows chỉ cho biết cờ cũ khi đặt cờ mới, nên đọc xong phải đặt lại."""
    flags = site.pipeline.call(ctypes.windll.kernel32.SetThreadExecutionState, 0x80000000)
    if flags & 1:
        site.pipeline.call(pipeline_module.keep_awake, True)
    return bool(flags & 1)


def test_calibration(site):
    choose(site, "sim")
    wait_for(lambda: site.pipeline.jpeg, 5)
    body = {"points": [[300, 600], [980, 600], [800, 300], [480, 300]], "width_m": 2, "depth_m": 3, "frame_w": 1280,
            "frame_h": 720}
    preview = site.post("/api/calibration?dry_run=1", json=body).json()
    assert preview["corners"] == [[300, 600], [980, 600], [800, 300], [480, 300]] and preview["grid"]
    assert telemetry(site)["floor"]["rect"] == [2.0, 2.0], "xem thử thì chưa được áp dụng"
    assert site.post("/api/calibration", json=body).status_code == 200
    wait_for(lambda: telemetry(site)["floor"]["rect"] == [2.0, 3.0], 2)
    site.post("/api/mode", json={"mode": "quick"})
    wait_for(lambda: telemetry(site)["mode"] == "quick", 2)
    site.post("/api/mode", json={"mode": "metric"})
    wait_for(lambda: telemetry(site)["mode"] == "metric", 2)
    choose(site, "sim")
    wait_for(lambda: (telemetry(site)["floor"] or {}).get("rect") == [2.0, 3.0], 2)  # tự nạp lại
    line = {**body, "points": [[0, 0], [100, 100], [200, 200], [300, 300]]}
    bad = site.post("/api/calibration?dry_run=1", json=line)
    assert bad.status_code == 400 and "tứ giác" in bad.json()["detail"]
    assert site.post("/api/calibration", json={**body, "width_m": 0}).status_code == 422


def test_settings(site):
    got = site.put("/api/settings", json={"d_safe_m": 99, "t_warn_s": 4, "horizon_s": 2, "siren_on": False,
                                          "groups": ["vehicle", "?"], "predictor": "os:system"}).json()
    assert (got["d_safe_m"], got["t_warn_s"], got["siren_on"], got["groups"]) == (3.0, 2.0, False, ["vehicle"])
    assert got["predictor"] == "kalman"
    got = site.put("/api/settings", json={"sharpen_on": False, "sharpen_level": 99}).json()
    assert (got["sharpen_on"], got["sharpen_level"]) == (False, 3.0)
    assert settings.load_settings().d_safe_m == 3.0
    assert site.post("/api/settings/reset").json() == Settings().as_dict()


def test_adding_videos(site):
    video = (site.folder / "videos" / "sân.mp4").read_bytes()
    assert site.put("/api/videos/ngã%20tư.mp4", content=video).status_code == 200
    assert "ngã tư.mp4" in [v["name"] for v in site.get("/api/videos").json()]
    assert site.put("/api/videos/ngã%20tư.mp4", content=video).status_code == 409
    assert site.put("/api/videos/hỏng.mp4", content=b"abc").status_code == 400
    for name in ("a.exe", "..%5Cx.mp4", "a:b.mp4", ".mp4"):
        assert site.put(f"/api/videos/{name}", content=video).status_code == 400, name
    assert sorted(os.listdir(site.folder / "videos")) == ["ngã tư.mp4", "sân.mp4"]


def test_full_gpu_memory_falls_back_to_cpu(tmp_path):
    class FullGpu:
        on_gpu, device_name, imgsz, infer_ms = True, "GPU giả", 960, 0.0

        def warmup(self, shape):
            if self.on_gpu:
                raise RuntimeError("CUDA out of memory")

        def fall_back_to_cpu(self):
            self.on_gpu = False
    pipeline, detector = Pipeline(Settings(), Recorder(tmp_path)), FullGpu()
    pipeline._prepare_detector(lambda: detector, (720, 1280))
    pipeline._run_commands(wait=0)
    assert pipeline._detector is detector and not detector.on_gpu and list(pipeline._system) == ["GPU"]


def test_picture_shows_while_the_gpu_is_choked(site, monkeypatch):
    """Từng có lỗi: đổi sang camera có cỡ hình khác lúc GPU nghẽn thì màn hình trống 5 đến 8 giây."""
    ready = lambda: site.pipeline._detector and "MODEL" not in [n["code"] for n in telemetry(site)["notices"]]
    wait_for(ready, 60)
    detector = site.pipeline._detector
    real = detector.warmup
    monkeypatch.setattr(detector, "warmup", lambda shape: (time.sleep(2), real(shape)))
    site.pipeline._warm_shape = None
    choose(site, "file", "sân.mp4")
    wait_for(lambda: site.pipeline.jpeg, 1)
    assert "MODEL" in [n["code"] for n in telemetry(site)["notices"]], "phải nói rõ là chưa nhận diện"
    wait_for(ready, 60)  # nguồn cũ có thể đang làm nóng dở nên phải làm nóng hai lượt; GPU bận thì mỗi lượt gần 10 giây
    assert site.pipeline._detector is detector


def test_real_detector_runs_in_pipeline(site):
    wait_for(lambda: "MODEL" not in [n["code"] for n in telemetry(site)["notices"]], 60)
    choose(site, "file", "sân.mp4")
    wait_for(lambda: telemetry(site)["perf"]["infer_ms"] and telemetry(site)["t"] > 1, 15)
    assert not [n for n in telemetry(site)["notices"] if n["code"] in ("SOURCE", "GPU", "MODEL")]
