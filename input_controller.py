"""Foreground and window-message keyboard controllers."""
from __future__ import annotations

import atexit
import ctypes
from ctypes import wintypes
import sys
import time


_TIMER_RESOLUTION_DLL = None
_TIMER_RESOLUTION_ACTIVE = False


def _release_process_timer_resolution() -> None:
    global _TIMER_RESOLUTION_ACTIVE
    if not _TIMER_RESOLUTION_ACTIVE or _TIMER_RESOLUTION_DLL is None:
        return
    try:
        _TIMER_RESOLUTION_DLL.timeEndPeriod(1)
    except Exception:
        pass
    _TIMER_RESOLUTION_ACTIVE = False


def _enable_process_timer_resolution() -> bool:
    global _TIMER_RESOLUTION_DLL, _TIMER_RESOLUTION_ACTIVE
    if _TIMER_RESOLUTION_ACTIVE:
        return True
    if sys.platform != "win32":
        return False
    try:
        winmm = ctypes.WinDLL("winmm", use_last_error=True)
        winmm.timeBeginPeriod.argtypes = [wintypes.UINT]
        winmm.timeBeginPeriod.restype = wintypes.UINT
        winmm.timeEndPeriod.argtypes = [wintypes.UINT]
        winmm.timeEndPeriod.restype = wintypes.UINT
        if winmm.timeBeginPeriod(1) != 0:
            return False
        _TIMER_RESOLUTION_DLL = winmm
        _TIMER_RESOLUTION_ACTIVE = True
        atexit.register(_release_process_timer_resolution)
        return True
    except Exception:
        return False


class InputController:
    """Legacy input: sends keys to the foreground application."""

    def __init__(self, hold_seconds: float = 0.055, gap_seconds: float = 0.12):
        try:
            import pyautogui
        except Exception as exc:
            raise RuntimeError("Для foreground-ввода установи pyautogui.") from exc
        self._pyautogui = pyautogui
        self._pyautogui.FAILSAFE = True
        self._pyautogui.PAUSE = 0.02
        self.hold_seconds = max(0.025, float(hold_seconds))
        self.gap_seconds = max(0.04, float(gap_seconds))

    def tap(self, key: str) -> None:
        self._pyautogui.keyDown(key)
        try:
            time.sleep(self.hold_seconds)
        finally:
            self._pyautogui.keyUp(key)
        time.sleep(self.gap_seconds)

    def tap_fast(self, key: str) -> None:
        # Foreground input keeps the conservative timing; PostMessage mode has
        # a dedicated short tap implementation below.
        self.tap(key)

    def tap_rotation_retry(self, key: str) -> None:
        """Foreground fallback for a rotation press that was not observed."""
        self.tap(key)

    def move_horizontal(self, delta: int) -> None:
        key = "d" if delta > 0 else "a"
        for _ in range(abs(int(delta))):
            self.tap(key)

    def move_horizontal_urgent(self, delta: int) -> None:
        # Foreground mode remains conservative; the game may ignore shorter taps.
        self.move_horizontal(delta)

    def tap_rotation_burst(self, key: str, urgent: bool = False) -> None:
        self.tap_fast(key)

    def move_horizontal_correction(self, delta: int) -> None:
        """Compatible slow-correction path for foreground mode."""
        self.move_horizontal(delta)

    def move_horizontal_retry(self, delta: int) -> None:
        """Foreground fallback for a missed urgent horizontal tap."""
        self.move_horizontal(delta)

    def move_horizontal_high_gravity(self, delta: int) -> None:
        """Foreground fallback; high-gravity timing is specific to PostMessage."""
        self.move_horizontal(delta)

    def move_horizontal_high_gravity_correction(self, delta: int) -> None:
        """Foreground fallback for one late-game correction."""
        self.move_horizontal(delta)

    def rotate(self, count: int, key: str = "w") -> None:
        for _ in range(int(count)):
            self.tap(key)

    def hard_drop(self) -> None:
        # Space is edge-triggered in Cristalix. Do not inherit the generic
        # 55 ms hold + 120 ms inter-key pause used for menu/slow controls.
        previous_pause = self._pyautogui.PAUSE
        self._pyautogui.PAUSE = 0.0
        try:
            self._pyautogui.keyDown("space")
            try:
                time.sleep(0.055)
            finally:
                self._pyautogui.keyUp("space")
        finally:
            self._pyautogui.PAUSE = previous_pause


def _find_hwnd(title_substring: str) -> tuple[int, str]:
    if sys.platform != "win32":
        raise OSError("Поиск HWND доступен только в Windows")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [enum_proc, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL

    needle = title_substring.casefold()
    matches: list[tuple[int, str]] = []

    @enum_proc
    def callback(hwnd, _lparam):
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if title and user32.IsWindowVisible(hwnd) and needle in title.casefold():
            matches.append((int(hwnd), title))
        return True

    user32.EnumWindows(callback, 0)
    if not matches:
        raise RuntimeError(f"Не найдено видимое окно с заголовком {title_substring!r}")
    if len(matches) > 1:
        formatted = "; ".join(f"0x{hwnd:X}: {title}" for hwnd, title in matches)
        raise RuntimeError(
            f"Найдено несколько окон по {title_substring!r}: {formatted}. "
            "Уточни --window-title так, чтобы совпадение было одно."
        )
    return matches[0]


class WindowMessageInputController:
    """Posts WM_KEYDOWN/WM_KEYUP to a game HWND without activating it.

    Horizontal moves are sent as a compact batch. The caller must verify the
    final position from a fresh captured frame and may issue a bounded correction.
    """

    VK = {
        "a": 0x41, "d": 0x44, "w": 0x57, "s": 0x53,
        "m": 0x4D, "space": 0x20,
    }

    def __init__(self, window_title: str, hold_seconds: float = 0.055,
                 gap_seconds: float = 0.12, move_hold_seconds: float = 0.018,
                 move_gap_seconds: float = 0.003, rotate_hold_seconds: float = 0.030,
                 rotate_gap_seconds: float = 0.005,
                 correction_hold_seconds: float = 0.035,
                 correction_gap_seconds: float = 0.012):
        if sys.platform != "win32":
            raise OSError("Фоновый ввод WM_* доступен только в Windows")
        self.high_resolution_timer_active = _enable_process_timer_resolution()
        self.hwnd, self.title = _find_hwnd(window_title)
        self.hold_seconds = max(0.015, float(hold_seconds))
        self.gap_seconds = max(0.0, float(gap_seconds))
        # A/D batches use short timings; W rotation gets a separate, slightly
        # longer profile because Cristalix may ignore very short rotation taps.
        self.move_hold_seconds = max(0.006, float(move_hold_seconds))
        self.move_gap_seconds = max(0.0, float(move_gap_seconds))
        self.rotate_hold_seconds = max(0.006, float(rotate_hold_seconds))
        self.rotate_gap_seconds = max(0.0, float(rotate_gap_seconds))
        self.correction_hold_seconds = max(0.010, float(correction_hold_seconds))
        self.correction_gap_seconds = max(0.005, float(correction_gap_seconds))
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.user32.IsWindow.argtypes = [wintypes.HWND]
        self.user32.IsWindow.restype = wintypes.BOOL
        self.user32.IsIconic.argtypes = [wintypes.HWND]
        self.user32.IsIconic.restype = wintypes.BOOL
        self.user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
        self.user32.MapVirtualKeyW.restype = wintypes.UINT
        self.user32.PostMessageW.argtypes = [
            wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
        ]
        self.user32.PostMessageW.restype = wintypes.BOOL

    def _ensure_target_available(self) -> None:
        if not self.user32.IsWindow(self.hwnd):
            raise RuntimeError("Окно игры закрыто или HWND больше недействителен")
        if self.user32.IsIconic(self.hwnd):
            raise RuntimeError(
                "Окно игры свёрнуто. WGC не выдаёт актуальные кадры для минимизированного окна; "
                "восстанови его и оставь позади других окон."
            )

    def _post(self, message: int, vk: int, lparam: int) -> None:
        self._ensure_target_available()
        ok = self.user32.PostMessageW(self.hwnd, message, vk, lparam)
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())

    def click_frame_point(self, frame_x: int, frame_y: int, *,
                          frame_width: int, frame_height: int,
                          hold_seconds: float = 0.075) -> tuple[int, int]:
        """Post a left click at a point in the WGC frame, without foregrounding the window."""
        self._ensure_target_available()
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Размер кадра для клика должен быть положительным")
        rect = wintypes.RECT()
        self.user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        self.user32.GetClientRect.restype = wintypes.BOOL
        if not self.user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
            raise ctypes.WinError(ctypes.get_last_error())
        client_width = int(rect.right - rect.left)
        client_height = int(rect.bottom - rect.top)
        if client_width <= 0 or client_height <= 0:
            raise RuntimeError("Не удалось определить размер клиентской области окна игры")

        client_x = int(round(float(frame_x) * client_width / float(frame_width)))
        client_y = int(round(float(frame_y) * client_height / float(frame_height)))
        client_x = min(max(client_x, 0), client_width - 1)
        client_y = min(max(client_y, 0), client_height - 1)
        packed = ((client_y & 0xFFFF) << 16) | (client_x & 0xFFFF)

        self._post(0x0200, 0, packed)  # WM_MOUSEMOVE
        self._post(0x0201, 0x0001, packed)  # WM_LBUTTONDOWN, MK_LBUTTON
        try:
            time.sleep(max(0.035, float(hold_seconds)))
        finally:
            if self.user32.IsWindow(self.hwnd):
                ok = self.user32.PostMessageW(self.hwnd, 0x0202, 0, packed)  # WM_LBUTTONUP
                if not ok:
                    raise ctypes.WinError(ctypes.get_last_error())
        return client_x, client_y

    def _tap_with_timing(self, key: str, hold_seconds: float, gap_seconds: float) -> None:
        normalized = key.casefold()
        if normalized not in self.VK:
            raise ValueError(f"Неподдерживаемая клавиша: {key!r}")
        vk = self.VK[normalized]
        scan = int(self.user32.MapVirtualKeyW(vk, 0)) & 0xFF
        down_lparam = 1 | (scan << 16)
        up_lparam = down_lparam | (1 << 30) | (1 << 31)
        self._post(0x0100, vk, down_lparam)  # WM_KEYDOWN
        try:
            if hold_seconds:
                time.sleep(hold_seconds)
        finally:
            # Always try to release even if the target became unavailable.
            if self.user32.IsWindow(self.hwnd):
                self.user32.PostMessageW(self.hwnd, 0x0101, vk, up_lparam)  # WM_KEYUP
        if gap_seconds:
            time.sleep(gap_seconds)

    def tap(self, key: str) -> None:
        self._tap_with_timing(key, self.hold_seconds, self.gap_seconds)

    def tap_fast(self, key: str) -> None:
        """Use the dedicated rotation profile for W in PostMessage mode."""
        self._tap_with_timing(key, self.rotate_hold_seconds, self.rotate_gap_seconds)

    def tap_rotation_retry(self, key: str) -> None:
        """Retry one unobserved rotation with a reliable isolated key press."""
        self._tap_with_timing(
            key,
            max(self.rotate_hold_seconds, 0.060),
            max(self.rotate_gap_seconds, 0.010),
        )

    def tap_rotation_final(self, key: str) -> None:
        """Last bounded rotation attempt before failing closed."""
        self._tap_with_timing(
            key,
            max(self.rotate_hold_seconds, 0.080),
            max(self.rotate_gap_seconds, 0.012),
        )

    def tap_rotation_burst(self, key: str, urgent: bool = False) -> None:
        """Send a short-but-reliable W pulse; verify the batch from a fresh frame."""
        # The former urgent 16-18 ms profile was intermittently ignored by the
        # game's input loop. 35 ms remains fast, but spans more than one input
        # tick on typical clients. The caller corrects from the observed pose.
        hold = min(max(self.rotate_hold_seconds, 0.035), 0.040)
        gap = min(max(self.rotate_gap_seconds, 0.003), 0.005)
        self._tap_with_timing(key, hold, gap)

    def move_horizontal(self, delta: int) -> None:
        """Send repeated fast A/D taps; caller verifies the final x."""
        delta = int(delta)
        if delta == 0:
            return
        key = "d" if delta > 0 else "a"
        for _ in range(abs(delta)):
            self._tap_with_timing(key, self.move_hold_seconds, self.move_gap_seconds)

    def move_horizontal_batched(self, delta: int) -> None:
        """Send a reliable normal-speed A/D batch with no per-cell screenshots.

        Cristalix can miss the configured 18 ms taps when several are queued
        back-to-back. 30 ms pulses are still sent as one compact batch; the
        caller verifies the resulting pose once after the whole sequence.
        """
        delta = int(delta)
        if delta == 0:
            return
        key = "d" if delta > 0 else "a"
        hold = min(max(self.move_hold_seconds, 0.030), 0.035)
        gap = min(max(self.move_gap_seconds, 0.005), 0.008)
        for _ in range(abs(delta)):
            self._tap_with_timing(key, hold, gap)

    def move_horizontal_urgent(self, delta: int) -> None:
        """Low-latency A/D batch reserved for pieces falling at high gravity."""
        delta = int(delta)
        if delta == 0:
            return
        key = "d" if delta > 0 else "a"
        # Very short 20 ms pulses were frequently lost or coalesced by
        # Cristalix while its input queue was busy. Use a slightly shorter
        # reliable pulse than the normal batch, but keep a real release gap.
        hold = min(max(self.move_hold_seconds, 0.027), 0.030)
        # Separate same-key presses by a visible game-loop release interval.
        gap = min(max(self.move_gap_seconds, 0.018), 0.020)
        for _ in range(abs(delta)):
            self._tap_with_timing(key, hold, gap)

    def move_horizontal_fast(self, delta: int) -> None:
        """Low-latency A/D batch used from the first move in PostMessage mode."""
        delta = int(delta)
        if delta == 0:
            return
        key = "d" if delta > 0 else "a"
        # 22-24 ms was the shortest pulse profile that remained reliable in the
        # user's high-level runs. Use it consistently from turn one.
        hold = min(max(self.move_hold_seconds, 0.022), 0.024)
        gap = min(max(self.move_gap_seconds, 0.001), 0.002)
        for _ in range(abs(delta)):
            self._tap_with_timing(key, hold, gap)

    def move_horizontal_fast_correction(self, delta: int) -> None:
        """One single-cell correction with the same calibrated fast pulse."""
        delta = int(delta)
        if delta == 0:
            return
        key = "d" if delta > 0 else "a"
        hold = min(max(self.move_hold_seconds, 0.022), 0.024)
        gap = min(max(self.move_gap_seconds, 0.001), 0.002)
        self._tap_with_timing(key, hold, gap)

    def move_horizontal_high_gravity(self, delta: int) -> None:
        """Backward-compatible alias for the calibrated fast A/D batch."""
        self.move_horizontal_fast(delta)

    def move_horizontal_high_gravity_correction(self, delta: int) -> None:
        """Backward-compatible alias for the calibrated fast one-cell tap."""
        self.move_horizontal_fast_correction(delta)

    def move_horizontal_correction(self, delta: int) -> None:
        """Send one deliberate correction tap with a longer key-down/up interval."""
        delta = int(delta)
        if delta == 0:
            return
        key = "d" if delta > 0 else "a"
        # Corrections are intentionally one cell at a time to avoid queuing a
        # second batch while the game is still resolving the previous one.
        self._tap_with_timing(key, self.correction_hold_seconds, self.correction_gap_seconds)

    def move_horizontal_retry(self, delta: int) -> None:
        """Use a stronger 30-35 ms pulse for corrections after a missed fast tap."""
        delta = int(delta)
        if delta == 0:
            return
        key = "d" if delta > 0 else "a"
        # Do not repeat the very short urgent pulse that may have been missed.
        # The caller waits for the input queue to drain before reaching here.
        hold = min(max(self.move_hold_seconds, 0.030), 0.035)
        gap = min(max(self.move_gap_seconds, 0.018), 0.020)
        for _ in range(abs(delta)):
            self._tap_with_timing(key, hold, gap)

    def move_horizontal_final_retry(self, delta: int) -> None:
        """Send one deliberately longer pulse after two verified no-progress attempts."""
        delta = int(delta)
        if delta == 0:
            return
        if abs(delta) != 1:
            raise ValueError("Финальная восстановительная коррекция должна быть ровно на одну клетку")
        key = "d" if delta > 0 else "a"
        # This is a last bounded probe, not the normal fast path. 50 ms is long
        # enough to survive a delayed client input tick but remains below the
        # game's usual key-repeat delay. It is called only with ample drop time.
        hold = min(max(self.move_hold_seconds, 0.050), 0.055)
        gap = min(max(self.move_gap_seconds, 0.010), 0.014)
        self._tap_with_timing(key, hold, gap)

    def rotate(self, count: int, key: str = "w") -> None:
        for _ in range(int(count)):
            self.tap(key)

    def hard_drop(self) -> None:
        # 16 ms pulses were intermittently ignored: logs then showed the old
        # piece as if it were the next spawn. Use a reliable 55 ms key-down but
        # keep the post-release gap at zero to avoid adding idle latency.
        self._tap_with_timing("space", 0.055, 0.0)


def focus_game_window(title_substring: str | None = "Minecraft") -> bool:
    """Activate a matching Windows game window; used only by foreground mode."""
    if not title_substring:
        return False
    try:
        import pygetwindow as gw
    except Exception:
        return False
    try:
        matches = gw.getWindowsWithTitle(title_substring)
        if not matches:
            return False
        window = matches[0]
        if window.isMinimized:
            window.restore()
        window.activate()
        time.sleep(0.35)
        return True
    except Exception:
        return False
