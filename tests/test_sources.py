"""N9 (Wi-Fi treo rồi sống lại), N10 (YOLO thật), địa chỉ camera và nhịp phát file."""
import subprocess
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pytest
from fake_camera import FakeCamera

from app import sources
from app.contracts import Detection
from app.sources import FileSource, file_video, url_camera


def make_video(path: Path, images, fps=30):
    h, w = images[0].shape[:2]
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                    f"{w}x{h}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", str(path)],
                   input=b"".join(i.tobytes() for i in images), check=True)
    return path


@pytest.fixture(scope="module")
def ramp(tmp_path_factory):
    """Video 1 giây trong thư mục có dấu; độ sáng của khung cho biết đó là khung số mấy."""
    folder = tmp_path_factory.mktemp("thư mục có dấu")
    return make_video(folder / "ngã tư.mp4", [np.full((120, 160, 3), 20 + 6 * k, np.uint8) for k in range(30)])


@pytest.mark.parametrize("text, url_title, key", [
    ("192.168.1.5:8080", "Camera 192.168.1.5:8080", "http://192.168.1.5:8080/video"),
    (" http://192.168.1.5:4747/video ", "Camera 192.168.1.5:4747", "http://192.168.1.5:4747/video"),
    ("rtsp://an:matkhau@10.0.0.2:554/live", "Camera 10.0.0.2:554", "rtsp://10.0.0.2:554/live"),
])
def test_camera_address(text, url_title, key):
    camera = url_camera(text)
    assert (camera.title, camera.key) == (url_title, key)


def test_password_in_query_is_hidden():
    camera = url_camera("http://1.2.3.4:81/videostream.cgi?user=an&pwd=matkhau")
    assert "matkhau" not in camera.key + camera.title


@pytest.mark.parametrize("text", ["", "192.168.1.5", "file:///C:/a.mp4", "ftp://1.2.3.4/x"])
def test_bad_camera_address(text):
    with pytest.raises(ValueError):
        url_camera(text)


def test_camera_stalls_then_recovers():
    phone = FakeCamera()
    camera = url_camera(phone.address)
    camera.start()
    try:
        assert camera.read(5) is not None
        phone.flowing.clear()
        time.sleep(0.2)
        camera.read(0)
        assert camera.read(0.7) is None, "không có khung mới thì phải biết ngay, không đợi OpenCV"
        time.sleep(3.5)
        assert camera.state == "reconnecting"
        phone.flowing.set()
        start = time.perf_counter()
        frame = camera.read(8)
        assert frame is not None and frame.epoch >= 1
        print(f"\nCó hình lại sau {time.perf_counter() - start:.1f}s")
    finally:
        camera.close()
        phone.close()


def index_of(frame):
    return round((frame.image.mean() - 17.3) / 6)  # nén H.264 làm ảnh tối đi 2,7 mức


def play(source, seconds):
    frames, end = [], time.perf_counter() + seconds
    while time.perf_counter() < end:
        if frame := source.read(0.05):
            frames.append(frame)
    return frames


def test_file_plays_at_real_speed_and_loops(ramp):
    source = FileSource(ramp, loop=True)
    frames = play(source, 1.5)
    assert 1.3 <= frames[-1].t - frames[0].t <= 1.55
    assert {f.epoch for f in frames} == {0, 1}
    assert all(b.t > a.t for a, b in zip(frames, frames[1:])), "thời gian không được lùi khi lặp"
    assert all(index_of(f) == f.seq % 30 for f in frames)
    source.close()


def test_slow_machine_skips_frames_instead_of_slowing_down(ramp):
    source = FileSource(ramp)
    start, last = time.perf_counter(), None
    for _ in range(6):
        last = source.read(0.05) or last
        time.sleep(0.12)
    assert last.t == pytest.approx(time.perf_counter() - start - 0.12, abs=0.08)
    source.close()


def test_pause_and_end(ramp):
    source = FileSource(ramp, loop=False)
    before = play(source, 0.4)[-1]
    source.pause(True)
    assert play(source, 0.3) == [] and source.state == "paused"
    source.pause(False)
    assert 0 < play(source, 0.1)[0].seq - before.seq <= 2
    play(source, 0.8)
    assert source.state == "ended"
    source.pause(False)
    assert index_of(play(source, 0.1)[0]) == 0, "phát lại phải từ đầu"
    source.close()


def test_unreadable_and_unknown_files(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "VIDEOS", tmp_path)
    (tmp_path / "hong.mp4").write_bytes(b"khong phai video")
    with pytest.raises(ValueError, match="Không đọc được"):
        file_video("hong.mp4")
    with pytest.raises(ValueError, match="Không tìm thấy"):
        file_video("../hong.mp4")


# --- Nhận diện ---------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def detector():
    from app.detector import Detector
    detector = Detector()
    detector.warmup((720, 600))
    return detector


def test_ids_stay_with_people(detector, tmp_path):
    import ultralytics
    raw = np.fromfile(Path(ultralytics.__file__).parent / "assets" / "bus.jpg", np.uint8)
    photo = cv2.imdecode(raw, cv2.IMREAD_COLOR)[300:1020]
    video = make_video(tmp_path / "xe buýt.mp4", [photo[:, 3 * k:3 * k + 600].copy() for k in range(60)])

    def follow():
        """ID của người đứng ở cột 283 của ảnh gốc, qua từng khung khi hình trượt ngang."""
        source, ids = FileSource(video), []
        for k in range(60):
            for d in detector.detect(source.frame_at(k).image, ("person",), k / 30):
                if abs((d.box[0] + d.box[2]) / 2 + 3 * k - 283) < 25:
                    ids.append(d.track_id)
        source.close()
        return ids
    first = follow()
    assert len(first) >= 55 and len(set(first)) == 1
    detector.reset()
    again = follow()
    assert set(again) == set(first), "sau khi đổi nguồn phải đánh số lại từ đầu"


@pytest.mark.parametrize("times, expected", [([4000, 900, 4300, 10], 960), ([4000] + [40] * 12, 640)])
def test_one_slow_run_does_not_lower_quality(times, expected):
    """Từng có lỗi: máy bận đúng lúc khởi động làm GPU khoẻ bị hạ xuống 640 cho tới khi tắt phần mềm."""
    from app.detector import Detector
    fake, runs = Detector.__new__(Detector), iter(times)
    fake.names, fake.on_gpu, fake.imgsz, fake.reset = {0: "person"}, True, 960, lambda: None
    fake._track = lambda image, classes: setattr(fake, "infer_ms", next(runs))
    fake.warmup((720, 1280))
    assert fake.imgsz == expected and fake.infer_ms <= 40
    if fake.lowered:  # chọn nguồn mới lúc GPU đã rảnh thì phải lấy lại độ chi tiết
        fake._track = lambda image, classes: setattr(fake, "infer_ms", 10)
        fake.warmup((720, 1280))
        assert not fake.lowered


def test_choked_gpu_does_not_block_the_camera_for_long(monkeypatch):
    from app import detector as module
    fake, runs = module.Detector.__new__(module.Detector), []
    fake.names, fake.on_gpu, fake.imgsz, fake.reset = {0: "person"}, True, 960, lambda: None
    fake._track = lambda image, classes: (runs.append(fake.imgsz), setattr(fake, "infer_ms", 4800))
    monkeypatch.setattr(module, "WARMUP_S", 0)
    fake.warmup((720, 1280))
    assert runs == [960, 960, 960, 640]


def test_cpu_fallback(detector):
    detector.fall_back_to_cpu()
    detector.warmup((720, 600))
    assert not detector.on_gpu and detector.imgsz == 480


def test_riders_and_held_items():
    from app.detector import drop_riders, is_held
    person = Detection(1, "person", (100, 100, 180, 300), 0.9)
    bike = Detection(2, "motorcycle", (90, 200, 200, 330), 0.9)
    assert drop_riders([person, bike]) == [bike]
    bystander = Detection(3, "person", (300, 100, 380, 300), 0.9)
    assert drop_riders([bystander, bike]) == [bystander, bike]
    assert is_held(Detection(4, "bottle", (150, 180, 165, 220), 0.9), person)
    assert not is_held(Detection(5, "sports ball", (120, 270, 150, 300), 0.9), person), "bóng dưới chân thì đang lăn"
