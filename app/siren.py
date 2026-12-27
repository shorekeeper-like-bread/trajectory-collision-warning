"""Còi dự phòng phát thẳng ra loa máy tính, dùng khi không trang nào kêu được: đóng tab, tab bị ngủ, bị chặn tiếng."""
import io
import logging
import threading
import wave
import winsound

import numpy as np

log = logging.getLogger(__name__)
RATE = 22050


def _wav() -> bytes:
    """Cùng hai tông 880 và 660 Hz, 3 giây như còi trên trang."""
    t = np.arange(3 * RATE) / RATE
    pitch = np.where((t * 4).astype(int) % 2, 660, 880)
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", ""))
        f.writeframes((np.sign(np.sin(2 * np.pi * pitch * t)) * 11000).astype("<i2").tobytes())
    return out.getvalue()


def _play():
    try:
        winsound.PlaySound(_wav(), winsound.SND_MEMORY)
    except RuntimeError:
        log.exception("Không phát được còi dự phòng ra loa")


def sound():
    log.warning("Không trang nào kêu còi được, phát còi dự phòng ra loa máy tính")
    threading.Thread(target=_play, daemon=True, name="Siren").start()
