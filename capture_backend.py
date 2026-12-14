"""Window/monitor capture sources used by online_agent.py.

WGC captures a restored window even when another window covers it. It does not
provide usable frames while the target is minimized to the taskbar.
"""
from __future__ import annotations

from typing import Optional
import sys

import numpy as np


class MSSFrameSource:
    """Legacy primary-monitor capture (requires the game to be visible)."""

    def __init__(self, monitor_id: int = 1):
        if sys.platform != "win32":
            raise OSError("MSSFrameSource is intended for Windows desktop capture")
        import mss

        self._mss_module = mss
        self._monitor_id = int(monitor_id)
        self._sct = None
        self._monitor = None

    def __enter__(self) -> "MSSFrameSource":
        self._sct = self._mss_module.mss()
        monitor_count = len(self._sct.monitors)
        if self._monitor_id < 0 or self._monitor_id >= monitor_count:
            self._sct.close()
            self._sct = None
            raise RuntimeError(
                f"Монитор {self._monitor_id} не найден; доступны индексы "
                f"0..{monitor_count - 1}"
            )
        self._monitor = self._sct.monitors[self._monitor_id]
        return self

    def grab(self, *, fresh: bool = False, timeout: float = 2.0) -> np.ndarray:
        del fresh, timeout
        if self._sct is None or self._monitor is None:
            raise RuntimeError("Источник MSS не открыт")
        # MSS returns BGRA; OpenCV consumes BGR.
        return np.asarray(self._sct.grab(self._monitor))[:, :, :3].copy()

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None
            self._monitor = None


class WGCFrameSource:
    """Persistent Windows Graphics Capture session for one window title."""

    def __init__(self, window_title: str, timeout: float = 2.0):
        if sys.platform != "win32":
            raise OSError("Windows Graphics Capture доступен только в Windows")
        if not window_title or not window_title.strip():
            raise ValueError("Для WGC необходимо указать --window-title")
        self.window_title = window_title
        self.timeout = max(0.1, float(timeout))
        self._capture = None

    def __enter__(self) -> "WGCFrameSource":
        try:
            from wgcapture import Capturer
        except ImportError as exc:
            raise RuntimeError(
                "Не установлен wgcapture. Выполни: python -m pip install wgcapture"
            ) from exc
        try:
            self._capture = Capturer(
                self.window_title,
                cursor=False,
                border=False,
            )
            self._capture.__enter__()
            return self
        except Exception as exc:
            self._capture = None
            detail = str(exc)
            if "minimiz" in detail.casefold():
                raise RuntimeError(
                    "WGC не получил кадр: окно Minecraft свёрнуто. "
                    "Восстанови его, но можешь оставить позади других окон."
                ) from exc
            raise RuntimeError(
                f"Не удалось открыть WGC-захват окна {self.window_title!r}: {detail}"
            ) from exc

    def grab(self, *, fresh: bool = False, timeout: Optional[float] = None) -> np.ndarray:
        if self._capture is None:
            raise RuntimeError("WGC источник не открыт")
        wait = self.timeout if timeout is None else max(0.05, float(timeout))
        try:
            frame = self._capture.grab(
                timeout=wait,
                new_frame=bool(fresh),
                format="bgr",
            )
        except Exception as exc:
            detail = str(exc)
            if "minimiz" in detail.casefold():
                raise RuntimeError(
                    "WGC перестал получать кадры: похоже, окно Minecraft свёрнуто. "
                    "Восстанови окно; перекрывать другими окнами можно."
                ) from exc
            raise RuntimeError(f"Ошибка чтения кадра WGC: {type(exc).__name__}: {detail}") from exc
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise RuntimeError("WGC вернул пустой кадр")
        if frame.ndim != 3 or frame.shape[2] not in (3, 4):
            raise RuntimeError(f"WGC вернул неожиданный формат кадра: {getattr(frame, 'shape', None)}")
        if frame.shape[2] == 4:
            # Defensive fallback for versions that ignore format='bgr'.
            frame = frame[:, :, :3]
        return np.ascontiguousarray(frame.copy())

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._capture is not None:
            try:
                self._capture.__exit__(exc_type, exc, tb)
            finally:
                self._capture = None
