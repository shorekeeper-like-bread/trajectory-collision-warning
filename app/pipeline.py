"""Vòng xử lý chính. Chỉ luồng này được chạm vào mô hình, bộ bám, Kalman và nguồn hình; API gửi lệnh qua call().
Vẽ và nén hình nằm ở luồng Painter, để báo động không phải đợi hình vẽ xong."""
import ctypes
import json
import logging
import queue
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass

import cv2
import numpy as np

from .contracts import Detection, Frame, Prediction, RiskPair, TrackState
from .ground import CameraEstimator, Ground, calibrate, load_calibration, save_calibration, virtual_camera
from .motion import MotionTracker
from .overlay import Overlay, draw
from .predictor import KalmanPredictor, load_predictor
from .recorder import Recorder
from .risk import RiskEngine
from .settings import SIGMA_SHOW, STEP_S, Settings
from .sharpen import sharpen
from .simulation import SimSource

log = logging.getLogger(__name__)

LOST_SIGNAL_S = 0.7
HEARTBEAT_S = 0.25
JPEG_QUALITY = 80
MAX_ERRORS = 10
REMEASURE_S = 60.0      # GPU còn nghẽn thì đo lại mất vài giây không có hình, đừng đo mỗi lần đổi nguồn
SLOW_FPS = 8
DRIFT_EVERY_S = 10.0
DRIFT_WARN, DRIFT_LIMIT = 0.01, 0.05   # phần bề ngang khung


@dataclass(frozen=True)
class Snapshot:
    seq: int
    telemetry: str
    alarm: str | None = None  # mã báo động đang diễn ra


class Pipeline(threading.Thread):
    def __init__(self, settings: Settings, recorder: Recorder):
        super().__init__(daemon=True, name="Pipeline")
        self.settings, self.recorder = settings, recorder
        self.snapshot = Snapshot(0, "{}")
        self.source = None
        self._commands: queue.SimpleQueue = queue.SimpleQueue()
        self._halt = threading.Event()
        self.on_publish = lambda: None  # server gắn vào để biết có khung mới
        self._painter = ThreadPoolExecutor(1, thread_name_prefix="Painter")
        self._painting: Future | None = None
        self._notices: dict[str, str] = {}         # còn hiệu lực tới khi đổi nguồn
        self._system: dict[str, str] = {}          # của máy, không theo nguồn
        self._detector = None
        self._motion, self._risk = MotionTracker(), RiskEngine()
        self._predictor = KalmanPredictor()
        try:
            self._predictor = load_predictor(settings.predictor)
        except Exception as e:  # plugin do người khác viết, lỗi gì cũng có thể
            log.exception("Không nạp được mô hình dự đoán %s", settings.predictor)
            self._system["PREDICTOR"] = f"Không nạp được mô hình dự đoán “{settings.predictor}” ({e}). Đang dùng Kalman."
        self._event_id = None
        self._clear_scene()

    # --- Gọi từ luồng khác ---------------------------------------------------------------------------------------

    def call(self, command, *args):
        """Chạy command(*args) trong luồng xử lý rồi trả kết quả về cho API, kể cả ngoại lệ."""
        future = Future()
        self._commands.put((command, args, future))
        return future.result(timeout=20)

    def close(self):
        self._halt.set()
        self.join(timeout=5)
        if self.source:
            self.source.close()
        self._settle_picture()
        self._painter.shutdown()
        self.recorder.close()

    # --- Lệnh, chạy trong luồng xử lý ----------------------------------------------------------------------------

    def set_source(self, source):
        if self.source:
            self.source.close()
        self._settle_picture()
        self.recorder.flush()
        self.source = source
        keep_awake(bool(source and source.live))
        self._notices.clear()
        self._clear_scene()
        if source and source.live:
            source.start()
        log.info("Nguồn hình: %s", source.title if source else "không có")
        self._publish()

    def playback(self, paused: bool | None, loop: bool | None):
        if self.source is None or self.source.live:
            raise ValueError("Chỉ tạm dừng hoặc lặp lại được với file video và mô phỏng.")
        if loop is not None and hasattr(self.source, "loop"):
            self.source.loop = loop
        if paused is not None:
            self.source.pause(paused)
        self._publish()

    def apply_settings(self, new: Settings):
        old, self.settings = self.settings, new
        if old.groups != new.groups:
            self._forget()
        quick = "quick_auto", "quick_h_m", "quick_pitch_deg"
        if any(getattr(old, k) != getattr(new, k) for k in quick) and self._ground and self._ground.mode == "quick":
            self._set_quick()
        self._polygon = None

    def set_mode(self, mode: str):
        frame = self._need_frame()
        self._want_quick = mode == "quick"
        for code in ("MOVED", "ASPECT"):
            self._notices.pop(code, None)
        self._load_ground(frame)
        if mode == "metric" and self._ground.mode != "metric":
            raise ValueError(self._notices.get("ASPECT") or "Chưa căn mặt sàn cho nguồn hình này.")
        self._forget()

    def save_calibration(self, points, width_m: float, depth_m: float, frame_w: int, frame_h: int):
        image = self._need_frame().image
        if image.shape[:2] != (frame_h, frame_w):
            raise ValueError("Khung hình vừa đổi kích thước. Hãy bấm Căn chỉnh 4 điểm sàn lại từ đầu.")
        save_calibration(self.source.key, points, width_m, depth_m, image)
        self.set_mode("metric")

    def raw_image(self) -> np.ndarray:
        """Hình chưa vẽ gì, để bấm 4 góc sàn."""
        image = self._need_frame().image.copy()
        if self.settings.sharpen_on:
            sharpen(image, self.settings.sharpen_level)
        return image

    def _need_frame(self) -> Frame:
        if self._frame is None:
            raise ValueError("Chưa có hình. Hãy chọn nguồn hình trước.")
        return self._frame

    # --- Vòng lặp ------------------------------------------------------------------------------------------------

    def run(self):
        threading.Thread(target=self._load_detector, daemon=True, name="LoadDetector").start()
        errors = 0
        while not self._halt.is_set():
            try:
                self._run_commands(wait=HEARTBEAT_S if self.source is None else 0)
                frame = self.source.read(0.05) if self.source else None
                if frame is not None:
                    self._process(frame)
                    self._processed_at = time.perf_counter()
                else:
                    self._idle()
                errors = 0
            except Exception:
                errors += 1
                log.exception("Lỗi ở một khung hình (lần %d liên tiếp)", errors)
                if errors >= MAX_ERRORS:
                    errors = 0
                    self.set_source(None)
                    self._notices["SOURCE"] = "Đã dừng vì lỗi lặp lại nhiều lần. Chi tiết nằm trong file logs/app.log."
                time.sleep(0.02)

    def _run_commands(self, wait: float):
        try:
            command, args, future = self._commands.get(timeout=wait) if wait else self._commands.get_nowait()
            while True:
                try:
                    future.set_result(command(*args))
                except Exception as e:
                    future.set_exception(e)
                command, args, future = self._commands.get_nowait()
        except queue.Empty:
            pass

    def _load_detector(self):
        """Nạp mô hình mất cả chục giây, để ở luồng riêng cho video và mô phỏng chạy ngay."""
        def load():
            from .detector import Detector
            return Detector(self.settings.model["weights"])
        self._prepare_detector(load, (720, 1280))

    def _prepare_detector(self, load, shape: tuple[int, int]):
        """Chạy ở luồng riêng. Trong lúc này vòng xử lý không giữ detector nên hai luồng không cùng chạm vào nó."""
        self._system["MODEL"] = "Đang nạp mô hình nhận diện, đợi vài giây…"
        try:
            detector = load()
            try:
                detector.warmup(shape)
            except RuntimeError:  # thường là chương trình khác chiếm hết bộ nhớ GPU
                self._leave_gpu(detector)
                detector.warmup(shape)
        except Exception as e:
            log.exception("Không nạp được mô hình nhận diện")
            self._system["MODEL"] = f"Không nạp được mô hình nhận diện: {e} Phần mô phỏng vẫn dùng được."
            return

        def ready():
            self._detector = detector
            self._warm_shape, self._warmed_at = shape, time.perf_counter()
            self._system.pop("MODEL", None)
            log.info("Nhận diện chạy trên %s, imgsz %d, %.0f ms/khung", detector.device_name, detector.imgsz,
                     detector.infer_ms)
        self._commands.put((ready, (), Future()))

    def _clear_scene(self):
        """Quên sạch mọi thứ thuộc về nguồn hình cũ."""
        self._frame: Frame | None = None
        self._canvas: np.ndarray | None = None
        self._ground: Ground | None = None
        self._drift = self._estimator = self._polygon = None
        self._want_quick = False
        self._shape = self._epoch = None
        self._done_at: deque[float] = deque()
        self._processed_at = self._started_at = time.perf_counter()
        self._published_at = 0.0
        self.jpeg: bytes | None = None  # hình mới nhất đã vẽ, server đọc thẳng từ đây
        if self._detector and self._detector.lowered and time.perf_counter() - self._warmed_at > REMEASURE_S:
            self._warm_shape = None  # lúc trước GPU bận nên bị hạ độ chi tiết, nguồn mới thì đo lại
        self._signal_lost = False
        self._no_feet_since = self._person_since = None
        self._show([], {}, [])
        self._motion.reset()
        self._risk.reset()

    def _forget(self):
        """Cảnh đứt đoạn hoặc hệ toạ độ vừa đổi: track cũ không còn so được với số đo mới."""
        self._motion.reset()
        self._risk.reset()
        if self._detector:
            self._detector.reset()
        self._show([], {}, [])

    def _show(self, tracks, predictions, pairs):
        self._tracks: list[TrackState] = tracks
        self._predictions: dict[int, Prediction] = predictions
        self._pairs: list[RiskPair] = pairs

    def _process(self, frame: Frame):
        shape = frame.image.shape[:2]
        if shape != self._shape:
            if self._shape is not None:
                self._settle_picture()
                self.recorder.flush()
            self._load_ground(frame)
        if (shape, frame.epoch) != (self._shape, self._epoch):
            self._forget()
            self._shape, self._epoch = shape, frame.epoch
        dt = min(max(frame.t - self._frame.t, 1 / 120), 0.5) if self._frame else 1 / 30
        self._frame, self._signal_lost = frame, False

        detections = self._detect(frame)
        self._check_drift(frame)
        self._guess_camera(frame.t, detections)
        settings = self.settings
        tracks = self._motion.step(detections, self._ground, frame.t, settings.d_safe_m)
        predictions = self._predict(tracks)
        pairs, events = self._risk.step(tracks, predictions, settings, frame.t, dt)
        self._show(tracks, predictions, pairs)
        self._watch_people(frame.t, detections)

        for event in events:
            self._event_id = self.recorder.trigger(event, frame.t, self.source.title, self._ground.mode,
                                                   save=not self.source.replaying)
            log.info("BÁO ĐỘNG %s: %s và %s, va chạm sau %.1f giây", self._event_id, *event.labels, event.pair.ttc)
        now = time.perf_counter()
        self._done_at.append(now)
        while self._done_at[0] < now - 2:
            self._done_at.popleft()
        self._publish()

        painted = self._painting
        if painted is None or painted.done():  # hình trước chưa vẽ xong thì bỏ qua hình này, không đợi
            self._painting = self._painter.submit(self._paint, frame.t, frame.image, self._ground, detections, tracks,
                                                  predictions, pairs, settings)
            if painted:
                self._keep_picture(painted)

    def _paint(self, t: float, *scene) -> tuple[float, np.ndarray, bytes]:
        """Chạy ở luồng Painter; chỉ đọc bản chụp của khung đó nên không cần khoá."""
        canvas = draw(*scene)
        self.jpeg = _encode(canvas)
        self.on_publish()
        return t, canvas, self.jpeg

    def _keep_picture(self, painted: Future):
        t, self._canvas, jpeg = painted.result()
        self.recorder.push(t, jpeg)

    def _settle_picture(self):
        """Đợi hình đang vẽ dở, để nó không lẫn sang nguồn khác hay clip khác."""
        painted, self._painting = self._painting, None
        if painted:
            wait([painted])
            if painted.exception() is None:
                self._keep_picture(painted)

    def _idle(self):
        now = time.perf_counter()
        if self._painting and self._painting.done():
            self._settle_picture()
        if self.source and self.source.live and self._frame and not self._signal_lost \
                and now - self._processed_at > LOST_SIGNAL_S:
            self._signal_lost = True
            self._forget()
            self._settle_picture()
            if self._canvas is not None:
                view = Overlay(self._canvas, self._ground)
                view.signal_lost()
                self.jpeg = _encode(view.canvas)
            self._publish()
        elif now - self._published_at >= HEARTBEAT_S:
            if self.source and self.source.live and now - self._processed_at > 5:
                self.recorder.flush()  # mất hình lâu quá, lưu phần clip đang có
            self._publish()

    def _detect(self, frame: Frame) -> list[Detection]:
        groups = self.settings.groups
        if frame.detections is not None:
            return [d for d in frame.detections if d.group in groups]
        if self._detector is None:
            return []
        if self._shape != self._warm_shape:
            # GPU đang nghẽn thì khởi động lại mất vài giây; hình vẫn phải hiện trong lúc đợi.
            detector, self._detector = self._detector, None
            threading.Thread(target=self._prepare_detector, args=(lambda: detector, self._shape), daemon=True,
                             name="WarmDetector").start()
            return []
        try:
            return self._detector.detect(frame.image, groups, frame.t)
        except RuntimeError:
            self._leave_gpu(self._detector)
            return self._detector.detect(frame.image, groups, frame.t)

    def _leave_gpu(self, detector):
        """Gọi trong khối except: lỗi không phải do GPU thì ném tiếp."""
        if not detector.on_gpu:
            raise
        log.exception("Lỗi GPU")
        detector.fall_back_to_cpu()
        self._system["GPU"] = "GPU gặp lỗi nên đã chuyển sang CPU, chạy chậm hơn. Tắt mở lại phần mềm để thử lại GPU."

    def _predict(self, tracks: list[TrackState]) -> dict[int, Prediction]:
        horizon = max(self.settings.horizon_s, self.settings.t_warn_s + 0.5)
        try:
            return self._predictor.predict(tracks, horizon, STEP_S)
        except Exception as e:
            if isinstance(self._predictor, KalmanPredictor):
                raise
            log.exception("Mô hình dự đoán %s bị lỗi", self._predictor.name)
            self._system["PREDICTOR"] = f"Mô hình dự đoán “{self._predictor.name}” bị lỗi ({e}). Đã chuyển về Kalman."
            self._predictor = KalmanPredictor()
            return self._predictor.predict(tracks, horizon, STEP_S)

    # --- Mặt sàn -------------------------------------------------------------------------------------------------

    def _load_ground(self, frame: Frame):
        h, w = frame.image.shape[:2]
        self._drift = self._estimator = self._polygon = None
        self._drift_state = None
        self._notices.pop("ASPECT", None)
        if not self._want_quick:
            try:
                saved = load_calibration(self.source.key, w, h)
                if saved:
                    self._ground, checker = saved
                    # Lưới của cảnh mô phỏng lặp lại đều nên so ảnh dễ nhầm, mà camera ảo cũng không thể bị xê dịch.
                    if self.source.key != SimSource.key:
                        self._drift, self._drift_at, self._drift_strikes = checker, frame.t, 0
                    return
            except (ValueError, KeyError, TypeError) as e:
                log.warning("Không dùng được bản căn sàn đã lưu: %r", e)
                reason = str(e) if type(e) is ValueError else "Bản căn sàn đã lưu bị hỏng."
                self._notices["ASPECT"] = reason + " Đang dùng Chế độ Test Nhanh, hãy căn lại mặt sàn."
            if isinstance(self.source, SimSource):
                self._ground = self.source.preset()
                return
        self._set_quick(w, h)

    def _set_quick(self, w: int | None = None, h: int | None = None):
        if w is None:
            h, w = self._shape
        s = self.settings
        self._ground = virtual_camera(s.quick_h_m, s.quick_pitch_deg, w, h)
        self._estimator = CameraEstimator(w, h) if s.quick_auto else None
        self._polygon = None
        if self._shape:
            self._forget()

    def _check_drift(self, frame: Frame):
        if self._drift is None or frame.t < self._drift_at:
            return
        shift = self._drift.shift(frame.image)
        self._drift_at = frame.t + DRIFT_EVERY_S
        if shift is None:
            self._drift_state = "unknown"
            return
        self._drift_state = "ok" if shift < DRIFT_WARN else "moved"
        if shift < DRIFT_WARN:
            self._notices.pop("MOVED", None)
        if shift < DRIFT_LIMIT:
            self._drift_strikes = 0
            if shift >= DRIFT_WARN:
                self._notices["MOVED"] = "Máy quay có vẻ đã bị dịch so với lúc căn sàn. Hãy căn lại mặt sàn."
            return
        self._drift_strikes += 1
        self._drift_at = frame.t + 1  # một lần có thể do ai đó che ống kính, đo lại rồi mới kết luận
        if self._drift_strikes >= 2:
            log.warning("Máy quay dịch %.0f%% bề ngang, bỏ bản căn sàn", shift * 100)
            self._notices["MOVED"] = ("Máy quay đã bị dịch nhiều so với lúc căn sàn nên đã chuyển sang Chế độ Test "
                                      "Nhanh. Hãy căn lại mặt sàn.")
            self._want_quick = True
            self._load_ground(frame)
            self._forget()

    def _guess_camera(self, t: float, detections: list[Detection]):
        if self._estimator is None or not (guess := self._estimator.add(t, detections)):
            return
        (h, pitch), (old_h, old_pitch) = guess, self._ground.camera
        if abs(h / old_h - 1) > 0.1 or abs(pitch - old_pitch) > 3:
            log.info("Đoán máy quay cao %.1f m, chúi %.0f độ", h, pitch)
            self._ground = virtual_camera(h, pitch, self._shape[1], self._shape[0])
            self._polygon = None
            self._forget()

    # --- Thông báo và dữ liệu gửi đi -----------------------------------------------------------------------------

    def _watch_people(self, t: float, detections: list[Detection]):
        people = [d for d in detections if d.cls == "person"]
        if not people or any(not d.truncated for d in people):
            self._no_feet_since = None
        elif self._no_feet_since is None:
            self._no_feet_since = t
        if people and self._person_since is None:
            self._person_since = t

    def _all_notices(self, now: float) -> list[dict]:
        found = {**self._system, **self._notices}
        source, frame = self.source, self._frame
        if self.recorder.disk_full:
            found["DISK"] = "Ổ đĩa còn dưới 1 GB nên ngừng lưu clip. Nhật ký vẫn được ghi."
        if source and source.live and self._signal_lost:
            found["SOURCE"] = "Mất tín hiệu, đang tự kết nối lại mỗi 2 giây."
        elif source and (source.state == "error" or source.state == "reconnecting" and frame is None):
            found["SOURCE"] = source.problem
        if source and frame and source.state == "live":
            if self._no_feet_since is not None and frame.t - self._no_feet_since > 2:
                found["NO_FEET"] = ("Không thấy chân của người trong khung. Đặt máy cao hơn hoặc lùi xa hơn thì radar "
                                    "mới đúng.")
            elif self._estimator and not self._estimator.done and self._person_since is not None \
                    and frame.t - self._person_since > 15:
                found["GUESS"] = ("Chưa đoán được góc máy vì chưa thấy trọn người từ đầu đến chân. Số mét chỉ là ước "
                                  "chừng, nên căn mặt sàn để cảnh báo đúng.")
            fps = self._fps(now)
            if fps < SLOW_FPS and now - self._started_at > 5 and len(self._done_at) > 1:
                found["SLOW"] = f"Máy đang xử lý {fps:.0f} khung/giây nên cảnh báo có thể trễ hơn."
            if source.replaying:
                found["REPLAY"] = "Đang phát lặp lại: còi vẫn kêu nhưng không ghi thêm nhật ký và clip."
        return [{"code": code, "text": text} for code, text in found.items()]

    def _fps(self, now: float) -> float:
        times = [t for t in self._done_at if t > now - 2]
        return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0

    def _state(self) -> str:
        if self.source is None:
            return "none"
        return "reconnecting" if self._signal_lost else self.source.state

    def _publish(self):
        now = self._published_at = time.perf_counter()
        ground, source, detector = self._ground, self.source, self._detector
        floor = None
        if ground:
            if self._polygon is None:
                h, w = self._frame.image.shape[:2]
                self._polygon = ground.view_polygon(w, h, SIGMA_SHOW * self.settings.d_safe_m)
            floor = {"polygon": self._polygon, "rect": ground.rect, "drift": self._drift_state,
                     "cam": ground.camera and {"h": ground.camera[0], "pitch": ground.camera[1],
                                               "auto": self.settings.quick_auto}}
        state = self._state()
        pairs = self._pairs if state == "live" else []
        risky = {n for pair in pairs for n in (pair.a, pair.b)}
        seq = self.snapshot.seq + 1
        telemetry = {
            "seq": seq,
            "t": round(self._frame.t, 3) if self._frame else 0,
            "mode": ground.mode if ground else None,
            "source": {"state": state, "name": source.title if source else "", "live": bool(source and source.live),
                       "loop": getattr(source, "loop", None),
                       "age_ms": round((now - self._frame.t) * 1000) if source and source.live and self._frame else 0},
            "perf": {"fps": round(self._fps(now), 1), "infer_ms": round(detector.infer_ms, 1) if detector else None,
                     "device": ("GPU" if detector.on_gpu else "CPU") if detector else None,
                     "imgsz": detector.imgsz if detector else None},
            "floor": floor,
            "objects": [self._object(track, track.id in risky) for track in self._tracks
                        if track.attached_to is None and not track.truncated],
            "pairs": [{"a": p.a, "b": p.b, "ttc": round(p.ttc, 2), "dcpa": round(p.dcpa, 2),
                       "x": round(p.point[0], 2), "y": round(p.point[1], 2)} for p in pairs],
            "alarm": {"active": bool(pairs), "event_id": self._event_id},
            "notices": self._all_notices(now),
        }
        # allow_nan=False: một số NaN làm trình duyệt không đọc được cả gói, thà lỗi ngay ở đây để thấy trong log.
        self.snapshot = Snapshot(seq, json.dumps(telemetry, ensure_ascii=False, allow_nan=False),
                                 self._event_id if pairs else None)
        self.on_publish()

    def _object(self, track: TrackState, risk: bool) -> dict:
        x, y, vx, vy = (round(float(v), 3) for v in track.x)
        future = []
        prediction = self._predictions.get(track.id)
        if prediction is not None and not track.still:
            every = round(0.5 / STEP_S)
            for k in range(every, len(prediction.times), every):
                if prediction.times[k] <= self.settings.horizon_s + 1e-9:
                    future.append([round(float(v), 2) for v in (prediction.times[k], *prediction.mean[k],
                                                                prediction.sigma[k])])
        return {"id": track.id, "group": track.group, "label": track.info.label, "x": x, "y": y, "vx": vx, "vy": vy,
                "r": round(self.settings.d_safe_m / 2 + track.info.extra, 2), "still": track.still,
                "usable": track.usable, "lost": track.lost, "risk": risk,
                "trail": [[round(px, 2), round(py, 2)] for px, py in track.trail[-30::2]], "pred": future}


def keep_awake(on: bool):
    """Máy tự ngủ thì cảnh báo tắt theo mà không ai biết. Windows gắn cờ này với luồng gọi nó và tự bỏ khi luồng đó tắt."""
    continuous, system, display = 0x80000000, 0x1, 0x2
    ctypes.windll.kernel32.SetThreadExecutionState(continuous | (system | display if on else 0))


def _encode(canvas: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()


def preview_calibration(points, width_m: float, depth_m: float, frame_w: int, frame_h: int) -> dict:
    """Lưới sàn vẽ thử lên hình để người dùng so với vân gạch trước khi lưu."""
    ground, corners, error_m = calibrate(points, width_m, depth_m, frame_w, frame_h)
    step = next(s for s in (0.5, 1, 2, 5, 10, 20, 50) if max(width_m, depth_m) / s <= 8 or s == 50)
    xs = np.arange(-np.floor(width_m / step), 2 * np.ceil(width_m / step) + 1) * step
    ys = np.arange(0, 2 * np.ceil(depth_m / step) + 1) * step
    lines = [((x, 0), (x, ys[-1])) for x in xs] + [((xs[0], y), (xs[-1], y)) for y in ys]
    px, ok = ground.to_image(np.array(lines, float).reshape(-1, 2))
    grid = px.reshape(-1, 4)[ok.reshape(-1, 2).all(axis=1)].round(1).tolist()
    quality = "good" if error_m < 0.15 else "fair" if error_m <= 0.4 else "poor"
    return {"corners": corners.round(1).tolist(), "grid": grid, "step_m": step, "error_m": round(error_m, 3),
            "quality": quality}
