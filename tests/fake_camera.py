"""Điện thoại giả: server MJPEG có thể "treo" như Wi-Fi yếu (socket còn mở nhưng không gửi gì)."""
import socket
import threading
import time

import cv2
import numpy as np


class FakeCamera:
    def __init__(self):
        self.flowing = threading.Event()
        self.flowing.set()
        self._socket = socket.create_server(("127.0.0.1", 0))
        self.address = f"127.0.0.1:{self._socket.getsockname()[1]}"
        noise = np.random.default_rng(0).integers(0, 255, (360, 640, 3), np.uint8)
        self._jpeg, self._turned = (cv2.imencode(".jpg", image)[1].tobytes() for image in (noise, np.rot90(noise)))
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                client, _ = self._socket.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _serve(self, client):
        with client:
            try:
                client.recv(4096)
                self.flowing.wait()
                client.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=f\r\n\r\n")
                while True:
                    self.flowing.wait()
                    client.sendall(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(self._jpeg)
                                   + self._jpeg + b"\r\n")
                    time.sleep(0.04)
            except OSError:
                pass  # phần mềm đã ngắt kết nối, đúng như điện thoại thật gặp phải

    def turn(self):
        """Người dùng xoay điện thoại từ ngang sang dọc hoặc ngược lại, kết nối vẫn giữ nguyên."""
        self._jpeg, self._turned = self._turned, self._jpeg

    def close(self):
        self._socket.close()
        self.flowing.set()
