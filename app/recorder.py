"""Giữ 5 giây hình gần nhất, ghi clip 10 giây quanh mỗi lần báo động và nhật ký alerts/index.jsonl."""
import json
import logging
import os
import shutil
import subprocess
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import imageio_ffmpeg

from .contracts import Event
from .settings import ALERTS

log = logging.getLogger(__name__)

BEFORE_S = AFTER_S = 5.0
CLIP_FPS = 25
MIN_FREE = 1_000_000_000


class Recorder:
    """push, trigger, flush chỉ gọi từ luồng xử lý chính; phần đọc nhật ký gọi từ luồng nào cũng được."""

    def __init__(self, folder: Path = ALERTS):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self._index = folder / "index.jsonl"
        self._ring: deque[tuple[float, bytes]] = deque()
        self._clip: dict | None = None         # clip đang chờ đủ 5 giây sau
        self._lock = threading.Lock()
        self._pending: set[str] = set()
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="ClipWriter")
        self.disk_full = False
        for part in folder.glob("????????-??????_*.part.mp4"):  # sót lại khi máy tắt giữa lúc đang ghi
            part.unlink(missing_ok=True)
        self._entries = self._load()
        self._ids = {entry["id"] for entry in self._entries}

    def _load(self) -> list[dict]:
        entries = []
        if self._index.exists():
            text = self._index.read_text(encoding="utf-8", errors="replace")
            for line in text.splitlines():
                try:
                    entry = json.loads(line)
                    entry["id"], entry["clip"]
                    entries.append(entry)
                except (ValueError, KeyError, TypeError):
                    log.warning("Bỏ qua một dòng hỏng trong %s", self._index.name)
            if text and not text.endswith("\n"):  # dòng cuối viết dở, đừng để dòng mới dính vào nó
                with self._index.open("a", encoding="utf-8") as f:
                    f.write("\n")
        return entries

    def push(self, t: float, jpeg: bytes):
        self._ring.append((t, jpeg))
        while self._ring[0][0] < t - BEFORE_S:
            self._ring.popleft()
        if self._clip:
            self._clip["frames"].append((t, jpeg))
            if t >= self._clip["end"]:
                self._finish()

    def trigger(self, event: Event, t: float, source: str, mode: str, save: bool) -> str:
        """Ghi nhận một báo động, trả về mã sự kiện. save=False: chỉ cấp mã để hú còi."""
        now = datetime.now()
        base = event_id = f"{now:%Y%m%d-%H%M%S}_{event.pair.a}-{event.pair.b}"
        n = 1
        while event_id in self._ids:
            n += 1
            event_id = f"{base}_{n}"
        self._ids.add(event_id)
        if not save:
            return event_id
        if self._clip is None:
            self.disk_full = shutil.disk_usage(self.folder).free < MIN_FREE
            if not self.disk_full:
                name = f"{event_id}.mp4"
                self._clip = {"name": name, "start": t - BEFORE_S, "end": t + AFTER_S, "frames": list(self._ring)}
                with self._lock:
                    self._pending.add(name)
        pair = event.pair
        entry = {"id": event_id, "time": now.isoformat(timespec="seconds"), "source": source, "mode": mode,
                 "a": event.labels[0], "b": event.labels[1], "ttc": round(pair.ttc, 2), "dcpa": round(pair.dcpa, 2),
                 "x": round(pair.point[0], 2), "y": round(pair.point[1], 2),
                 "clip": self._clip and self._clip["name"]}
        with self._lock:
            self._entries.append(entry)
        try:
            with self._index.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            log.exception("Không ghi được nhật ký %s", self._index)
        return event_id

    def flush(self):
        """Đổi nguồn hoặc tắt máy: ghi ngay phần đã có, không trộn hình của hai nguồn vào một clip."""
        if self._clip:
            self._finish()
        self._ring.clear()

    def _finish(self):
        clip, self._clip = self._clip, None
        self._writer.submit(self._write, clip["name"], clip["frames"], clip["start"], clip["end"])

    def _write(self, name: str, frames: list[tuple[float, bytes]], start: float, end: float):
        path = self.folder / name
        part = path.with_suffix(".part.mp4")
        try:
            first, last = max(start, frames[0][0]), min(end, frames[-1][0])
            steady, k = [], 0
            for n in range(max(1, round((last - first) * CLIP_FPS))):  # khung về không đều → 25 khung/giây đều
                while k + 1 < len(frames) and frames[k + 1][0] <= first + n / CLIP_FPS:
                    k += 1
                steady.append(frames[k][1])
            subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(CLIP_FPS),
                 "-c:v", "mjpeg", "-i", "-", "-vf",
                 "scale=trunc(iw/2)*2:trunc(ih/2)*2:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset",
                 "veryfast", "-crf", "23", "-movflags", "+faststart", str(part)],
                input=b"".join(steady), check=True, capture_output=True, timeout=120,
                # Ưu tiên thấp để không giành CPU với phần cảnh báo.
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            os.replace(part, path)
            log.info("Đã lưu clip %s (%.1f giây)", name, len(steady) / CLIP_FPS)
        except (OSError, subprocess.SubprocessError) as e:
            log.error("Không ghi được clip %s: %s %s", name, e, getattr(e, "stderr", None) or b"")
            part.unlink(missing_ok=True)
        finally:
            with self._lock:
                self._pending.discard(name)

    def alerts(self, limit: int = 200) -> dict:
        """Nhật ký mới nhất trước, kèm tình trạng clip: ready, saving, none (không ghi) hoặc missing."""
        with self._lock:
            latest, total, pending = self._entries[:-limit - 1:-1], len(self._entries), set(self._pending)
        items = []
        for entry in latest:
            clip = entry["clip"]
            status = ("none" if not clip else "saving" if clip in pending else
                      "ready" if self._path(clip).exists() else "missing")
            items.append({**entry, "clip_status": status})
        # Trên Windows, DirEntry giữ sẵn kích thước, nên file .part vừa đổi tên giữa chừng không gây lỗi
        used = sum(e.stat().st_size for e in os.scandir(self.folder) if e.name.endswith(".mp4"))
        return {"items": items, "total": total, "size_mb": round(used / 1e6, 1)}

    def clip_path(self, event_id: str) -> Path | None:
        with self._lock:
            clip = next((e["clip"] for e in reversed(self._entries) if e["id"] == event_id), None)
        path = self._path(clip) if clip else None
        return path if path and path.exists() else None

    def _path(self, clip: str) -> Path:
        return self.folder / Path(clip).name  # nhật ký là file chữ ai cũng sửa được, đừng để nó trỏ ra ngoài

    def close(self):
        self.flush()
        self._writer.shutdown(wait=True)
