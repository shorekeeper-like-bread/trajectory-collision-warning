"""Khởi động: chọn cổng, chạy server, mở trình duyệt."""
import json
import logging
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from logging.handlers import RotatingFileHandler

import uvicorn

from .pipeline import Pipeline
from .recorder import Recorder
from .server import APP_ID, create_app
from .settings import LOGS, load_settings

PORTS = range(8000, 8011)
log = logging.getLogger("app")


def is_ours(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as reply:
            return json.load(reply).get("app") == APP_ID
    except (OSError, ValueError, AttributeError):
        return False


def claim_port() -> tuple[socket.socket | None, int]:
    """Giữ cổng trống đầu tiên. (None, cổng) nghĩa là phần mềm này đang chạy sẵn ở đó."""
    for port in PORTS:
        sock = socket.socket()
        # Thiếu cờ này, Windows cho hai chương trình cùng nghe một cổng.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind(("127.0.0.1", port))
            return sock, port
        except OSError:
            sock.close()
            if is_ours(port):
                return None, port
    sys.exit("Các cổng từ 8000 đến 8010 đều đang bận. Khởi động lại máy rồi thử lại.")


def open_when_ready(port: int):
    for _ in range(100):
        if is_ours(port):
            webbrowser.open(f"http://127.0.0.1:{port}")
            return
        time.sleep(0.1)


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    show_browser = "--no-browser" not in sys.argv
    sock, port = claim_port()
    url = f"http://127.0.0.1:{port}"
    if sock is None:
        print(f"Phần mềm đang chạy sẵn tại {url}")
        if show_browser:
            webbrowser.open(url)
        return
    LOGS.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[RotatingFileHandler(LOGS / "app.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8")])
    print(f"CẢNH BÁO VA CHẠM SỚM\n\n  Địa chỉ: {url}\n  Giữ cửa sổ này mở. Muốn tắt thì bấm Ctrl+C hoặc đóng cửa sổ.\n")
    if show_browser:
        threading.Thread(target=open_when_ready, args=(port,), daemon=True).start()
    app = create_app(Pipeline(load_settings(), Recorder()))
    # Luồng hình không bao giờ tự kết thúc, không có hạn chờ này thì Ctrl+C bị treo.
    config = uvicorn.Config(app, log_config=None, access_log=False, timeout_graceful_shutdown=2)
    try:
        uvicorn.Server(config).run(sockets=[sock])
    except KeyboardInterrupt:
        pass  # uvicorn đã dọn xong rồi mới ném lại Ctrl+C; để lọt ra thì người dùng thấy cả trang báo lỗi
    print("Đã tắt.")


if __name__ == "__main__":
    main()
