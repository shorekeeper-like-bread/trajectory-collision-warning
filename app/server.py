"""API, luồng hình MJPEG và WebSocket. Chỉ phục vụ trang của chính phần mềm trên máy này."""
import asyncio
import json
import logging
import mimetypes
import os
import shutil
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import unquote

import cv2
from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, FiniteFloat
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import siren
from .pipeline import Pipeline, preview_calibration
from .recorder import MIN_FREE
from .settings import ALERTS, GROUPS, LIMITS, STATIC, VIDEOS, Settings, save_settings
from .simulation import SimSource
from .sources import VIDEO_TYPES, FileSource, file_video, list_videos, scan_cameras, url_camera, usb_camera

log = logging.getLogger(__name__)

# Windows hay khai báo .js là text/plain trong registry, khi đó trình duyệt từ chối chạy module.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")

APP_ID = "ttc-radar"
SIREN_WAIT_S = 0.3  # quá hạn này mà chưa trang nào báo đã kêu thì máy tự kêu
Metres = Annotated[FiniteFloat, Field(ge=0.2, le=200)]
Pixels = Annotated[int, Field(ge=16, le=16384)]


class SourceIn(BaseModel):
    kind: Literal["url", "usb", "file", "sim"]
    value: str | int | None = None
    loop: bool = True


class PlaybackIn(BaseModel):
    paused: bool | None = None
    loop: bool | None = None


class ModeIn(BaseModel):
    mode: Literal["metric", "quick"]


class CalibrationIn(BaseModel):
    points: Annotated[list[tuple[FiniteFloat, FiniteFloat]], Field(min_length=4, max_length=4)]
    width_m: Metres
    depth_m: Metres
    frame_w: Pixels
    frame_h: Pixels


class OnlyOurPage:
    """Trang web lạ đang mở trong cùng trình duyệt vẫn gọi được tới 127.0.0.1, nên phải chặn ở đây:
    không cho nó điều khiển phần mềm, nối WebSocket hay nhúng hình camera."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        origin = headers.get(b"origin")
        foreign = origin is not None and origin != b"http://" + headers.get(b"host", b"")
        cross_site = headers.get(b"sec-fetch-site") in (b"cross-site", b"same-site") and scope["path"].startswith("/api/")
        if scope["type"] == "websocket":
            if foreign:
                return await send({"type": "websocket.close", "code": 1008})
            return await self.app(scope, receive, send)
        if cross_site or (foreign and scope["method"] not in ("GET", "HEAD")):
            return await JSONResponse({"detail": "Yêu cầu từ trang web khác bị từ chối."}, 403)(scope, receive, send)

        async def guarded(message):
            if message["type"] == "http.response.start":
                message["headers"] = [*message["headers"], (b"cross-origin-resource-policy", b"same-origin"),
                                      (b"x-content-type-options", b"nosniff")]
                if scope["path"].startswith("/static/"):  # cập nhật phần mềm xong thì trang phải mới theo ngay
                    message["headers"].append((b"cache-control", b"no-cache"))
            await send(message)
        await self.app(scope, receive, guarded)


def make_source(body: SourceIn):
    if body.kind == "sim":
        return SimSource()
    if body.kind == "usb":
        if not isinstance(body.value, int) or not 0 <= body.value <= 9:
            raise ValueError("Số camera không hợp lệ.")
        return usb_camera(body.value)
    if not isinstance(body.value, str):
        raise ValueError("Thiếu địa chỉ camera hoặc tên video.")
    return url_camera(body.value) if body.kind == "url" else file_video(body.value, body.loop)


def create_app(pipeline: Pipeline) -> FastAPI:
    # Không hỏi vòng bằng asyncio.sleep(vài ms): đồng hồ asyncio trên Windows nhảy từng nấc 15,6 ms, hẹn ngắn hơn
    # một nấc bị coi là tới giờ ngay. Hai luồng xem trở lên sẽ đánh thức nhau liên tục và bỏ đói luồng xử lý hình.
    fresh = asyncio.Event()

    def wake_viewers():
        fresh.set()  # đánh thức mọi luồng xem đang đợi, kể cả khi xoá cờ ngay sau đó
        fresh.clear()

    sounded: deque[str] = deque(maxlen=16)  # báo động mà ít nhất một trang đã kêu còi

    async def guard_siren():
        handled = None
        while True:
            alarm = pipeline.snapshot.alarm
            if alarm is None or alarm == handled:
                await fresh.wait()
                continue
            handled = alarm
            await asyncio.sleep(SIREN_WAIT_S)
            if alarm not in sounded and pipeline.settings.siren_on:
                siren.sound()

    @asynccontextmanager
    async def lifespan(_):
        loop = asyncio.get_running_loop()
        pipeline.on_publish = lambda: loop.call_soon_threadsafe(wake_viewers)
        pipeline.start()
        guard = asyncio.create_task(guard_siren())
        yield
        guard.cancel()
        await asyncio.to_thread(pipeline.close)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(OnlyOurPage)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(ValueError)
    async def bad_value(_, error: ValueError):
        return JSONResponse({"detail": str(error)}, 400)

    @app.get("/api/health")
    def health():
        return {"app": APP_ID, "ok": True}

    @app.get("/api/state")
    def state():
        return {"settings": pipeline.settings.as_dict(), "defaults": Settings().as_dict(), "limits": LIMITS,
                "groups": GROUPS, "telemetry": json.loads(pipeline.snapshot.telemetry)}

    # --- Hình và dữ liệu trực tiếp ---

    @app.get("/api/video_feed")
    async def video_feed():
        async def frames():
            shown = None
            yield b"--frame\r\n"
            while True:
                jpeg = pipeline.jpeg
                if jpeg is not None and jpeg is not shown:
                    shown = jpeg
                    # Gửi luôn vạch ngăn kế tiếp, nếu không Chrome đợi khung sau mới chịu vẽ khung này.
                    yield b"Content-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg) + jpeg + b"\r\n--frame\r\n"
                else:
                    await fresh.wait()
        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @app.websocket("/ws/telemetry")
    async def telemetry(socket: WebSocket):
        await socket.accept()

        async def listen():
            async for event_id in socket.iter_text():
                sounded.append(event_id[:80])
        listener = asyncio.create_task(listen())
        seen = 0
        try:
            while True:
                snapshot = pipeline.snapshot
                if snapshot.seq != seen:
                    seen = snapshot.seq
                    await socket.send_text(snapshot.telemetry)
                    await asyncio.sleep(1 / 40)
                else:
                    await fresh.wait()
        except (WebSocketDisconnect, RuntimeError):
            pass  # người dùng đóng tab
        finally:
            listener.cancel()

    @app.get("/api/snapshot")
    def raw_frame():
        jpeg = cv2.imencode(".jpg", pipeline.call(pipeline.raw_image), [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
        return Response(jpeg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # --- Nguồn hình ---

    @app.get("/api/cameras")
    def cameras():
        source = pipeline.source
        return scan_cameras(source.key if source else None)

    @app.post("/api/source")
    def choose_source(body: SourceIn):
        source = make_source(body)
        pipeline.call(pipeline.set_source, source)
        return {"title": source.title}

    @app.post("/api/source/stop")
    def stop_source():
        pipeline.call(pipeline.set_source, None)
        return {"ok": True}

    @app.post("/api/playback")
    def playback(body: PlaybackIn):
        pipeline.call(pipeline.playback, body.paused, body.loop)
        return {"ok": True}

    @app.get("/api/videos")
    def videos():
        return [{"name": p.name, "size_mb": round(p.stat().st_size / 1e6, 1)} for p in list_videos()]

    @app.put("/api/videos/{name}")
    async def add_video(name: str, request: Request):
        name = unquote(name).strip()
        path = VIDEOS / name
        if name != Path(name).name or name.startswith(".") or any(c in name or ord(c) < 32 for c in '<>:"|?*') \
                or not name.isprintable():
            raise ValueError("Tên video có ký tự không dùng được.")
        if path.suffix.lower() not in VIDEO_TYPES:
            raise ValueError("Chỉ nhận file .mp4, .avi, .mov hoặc .mkv.")
        if path.exists():
            raise HTTPException(409, "Đã có video cùng tên trong danh sách.")
        size = int(request.headers.get("content-length") or 0)
        VIDEOS.mkdir(exist_ok=True)
        if shutil.disk_usage(VIDEOS).free - size < MIN_FREE:
            raise HTTPException(507, "Ổ đĩa không còn đủ chỗ cho video này.")
        part = path.with_name(name + ".part")
        try:
            with part.open("wb") as f:
                async for chunk in request.stream():
                    f.write(chunk)
            (await asyncio.to_thread(FileSource, part)).close()  # ValueError nếu không phải video
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
        return {"name": name}

    # --- Mặt sàn và cài đặt ---

    @app.post("/api/calibration")
    def calibration(body: CalibrationIn, dry_run: bool = False):
        args = body.points, body.width_m, body.depth_m, body.frame_w, body.frame_h
        preview = preview_calibration(*args)
        if not dry_run:
            pipeline.call(pipeline.save_calibration, *args)
        return preview

    @app.post("/api/mode")
    def mode(body: ModeIn):
        pipeline.call(pipeline.set_mode, body.mode)
        return {"ok": True}

    def apply(settings: Settings) -> dict:
        pipeline.call(pipeline.apply_settings, settings)
        save_settings(settings)
        return settings.as_dict()

    @app.get("/api/settings")
    def get_settings():
        return pipeline.settings.as_dict()

    @app.put("/api/settings")
    def put_settings(patch: Annotated[dict, Body()]):
        # Hai khoá này nạp mã và mô hình từ đĩa nên chỉ đổi được bằng cách sửa file.
        return apply(pipeline.settings.merged({k: v for k, v in patch.items() if k not in ("predictor", "model")}))

    @app.post("/api/settings/reset")
    def reset_settings():
        now = pipeline.settings
        return apply(Settings(predictor=now.predictor, model=now.model))

    # --- Nhật ký ---

    @app.get("/api/alerts")
    def alerts():
        return pipeline.recorder.alerts()

    @app.get("/api/alerts/{event_id}/clip")
    def clip(event_id: str):
        path = pipeline.recorder.clip_path(event_id)
        if path is None:
            raise HTTPException(404, "Không có clip cho lần báo động này.")
        return FileResponse(path, media_type="video/mp4")

    @app.post("/api/alerts/open-folder")
    def open_folder():
        os.startfile(ALERTS)
        return {"ok": True}

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
