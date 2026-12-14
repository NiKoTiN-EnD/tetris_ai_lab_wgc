"""Probe whether a Minecraft/Crystalix window can be observed while minimized.

This is a diagnostic only. It never restores/focuses the game window and never
sends input unless --test-key is explicitly supplied.

Windows-only capture backend: PrintWindow(PW_RENDERFULLCONTENT). Many OpenGL
windows return a black/stale image, especially when minimized. A successful
Win32 return code does NOT guarantee that useful pixels were captured.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from pathlib import Path
import sys
import time

import cv2
import numpy as np


# Pure helpers are kept outside the Windows-only branch so they can be tested.
def make_key_lparams(vk: int) -> tuple[int, int]:
    """Return WM_KEYDOWN/WM_KEYUP lParam values with a scan code."""
    if sys.platform != "win32":
        raise OSError("Win32 keyboard messages are only available on Windows")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    scan = int(user32.MapVirtualKeyW(vk, 0)) & 0xFF
    down = 1 | (scan << 16)
    up = down | (1 << 30) | (1 << 31)
    return down, up


def pixel_quality(frame: np.ndarray) -> dict[str, float | bool]:
    """Heuristic indicators; they cannot prove that the image is current."""
    if frame.size == 0:
        return {"useful": False, "stddev": 0.0, "non_dark_ratio": 0.0}
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    stddev = float(gray.std())
    non_dark_ratio = float(np.mean(gray > 12))
    # Conservative filter for the typical all-black PrintWindow failure.
    useful = stddev >= 3.0 and non_dark_ratio >= 0.015
    return {"useful": useful, "stddev": stddev, "non_dark_ratio": non_dark_ratio}


if sys.platform != "win32":
    def main() -> None:
        raise SystemExit("background_probe.py работает только в Windows.")
else:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    dwmapi = ctypes.WinDLL("dwmapi", use_last_error=True)

    PW_RENDERFULLCONTENT = 0x00000002
    WM_KEYDOWN = 0x0100
    WM_KEYUP = 0x0101
    DIB_RGB_COLORS = 0
    BI_RGB = 0
    DWMWA_EXTENDED_FRAME_BOUNDS = 9

    class RECT(ctypes.Structure):
        _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG),
                    ("right", wintypes.LONG), ("bottom", wintypes.LONG)]

    class POINT(ctypes.Structure):
        _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

    class WINDOWPLACEMENT(ctypes.Structure):
        _fields_ = [("length", wintypes.UINT), ("flags", wintypes.UINT),
                    ("showCmd", wintypes.UINT), ("ptMinPosition", POINT),
                    ("ptMaxPosition", POINT), ("rcNormalPosition", RECT)]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class RGBQUAD(ctypes.Structure):
        _fields_ = [("rgbBlue", wintypes.BYTE), ("rgbGreen", wintypes.BYTE),
                    ("rgbRed", wintypes.BYTE), ("rgbReserved", wintypes.BYTE)]

    class BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", RGBQUAD * 1)]

    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    user32.EnumWindows.argtypes = [EnumWindowsProc, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetWindowPlacement.argtypes = [wintypes.HWND, ctypes.POINTER(WINDOWPLACEMENT)]
    user32.GetWindowPlacement.restype = wintypes.BOOL
    user32.GetWindowDC.argtypes = [wintypes.HWND]
    user32.GetWindowDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.PostMessageW.restype = wintypes.BOOL
    user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
    user32.MapVirtualKeyW.restype = wintypes.UINT
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
    gdi32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT,
                                wintypes.UINT, ctypes.c_void_p,
                                ctypes.POINTER(BITMAPINFO), wintypes.UINT]
    gdi32.GetDIBits.restype = ctypes.c_int
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    user32.PrintWindow.restype = wintypes.BOOL

    def list_windows(substr: str) -> list[tuple[int, str]]:
        found: list[tuple[int, str]] = []
        needle = substr.casefold()

        @EnumWindowsProc
        def callback(hwnd, _lparam):
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buffer, length + 1)
            title = buffer.value.strip()
            if title and user32.IsWindowVisible(hwnd) and needle in title.casefold():
                found.append((int(hwnd), title))
            return True

        user32.EnumWindows(callback, 0)
        return found

    def window_size(hwnd: int) -> tuple[int, int]:
        # Prefer the last normal rectangle when minimized; GetWindowRect can
        # describe the taskbar icon rather than the restored game dimensions.
        placement = WINDOWPLACEMENT()
        placement.length = ctypes.sizeof(WINDOWPLACEMENT)
        if user32.GetWindowPlacement(hwnd, ctypes.byref(placement)):
            r = placement.rcNormalPosition
            width, height = int(r.right - r.left), int(r.bottom - r.top)
            if width > 100 and height > 100:
                return width, height
        r = RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(r)):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(r.right - r.left), int(r.bottom - r.top)

    def capture_printwindow(hwnd: int) -> tuple[np.ndarray, bool]:
        width, height = window_size(hwnd)
        if not (100 <= width <= 8192 and 100 <= height <= 8192):
            raise RuntimeError(f"Необычный размер окна для захвата: {width}x{height}")
        window_dc = user32.GetWindowDC(hwnd)
        if not window_dc:
            raise ctypes.WinError(ctypes.get_last_error())
        mem_dc = gdi32.CreateCompatibleDC(window_dc)
        bitmap = gdi32.CreateCompatibleBitmap(window_dc, width, height)
        if not mem_dc or not bitmap:
            user32.ReleaseDC(hwnd, window_dc)
            raise ctypes.WinError(ctypes.get_last_error())
        old_obj = gdi32.SelectObject(mem_dc, bitmap)
        try:
            ok = bool(user32.PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT))
            info = BITMAPINFO()
            info.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            info.bmiHeader.biWidth = width
            info.bmiHeader.biHeight = -height  # top-down DIB
            info.bmiHeader.biPlanes = 1
            info.bmiHeader.biBitCount = 32
            info.bmiHeader.biCompression = BI_RGB
            buffer = (ctypes.c_ubyte * (width * height * 4))()
            # GetDIBits requires that the bitmap is no longer selected into a DC.
            if old_obj:
                gdi32.SelectObject(mem_dc, old_obj)
            lines = gdi32.GetDIBits(window_dc, bitmap, 0, height, ctypes.byref(buffer),
                                    ctypes.byref(info), DIB_RGB_COLORS)
            if not lines:
                raise ctypes.WinError(ctypes.get_last_error())
            bgra = np.frombuffer(buffer, dtype=np.uint8).reshape(height, width, 4)
            bgr = bgra[:, :, :3].copy()
            return bgr, ok
        finally:
            if old_obj:
                # Safe even if the bitmap was already deselected above.
                gdi32.SelectObject(mem_dc, old_obj)
            gdi32.DeleteObject(bitmap)
            gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(hwnd, window_dc)

    def post_test_key(hwnd: int, key_name: str) -> None:
        key_name = key_name.upper()
        if len(key_name) != 1 or not key_name.isalpha():
            raise ValueError("Для безопасного теста укажи одну латинскую букву, например M")
        vk = ord(key_name)
        down_lparam, up_lparam = make_key_lparams(vk)
        down_ok = user32.PostMessageW(hwnd, WM_KEYDOWN, vk, down_lparam)
        time.sleep(0.08)
        up_ok = user32.PostMessageW(hwnd, WM_KEYUP, vk, up_lparam)
        print(f"PostMessage {key_name}: keydown={'queued' if down_ok else 'FAILED'}, "
              f"keyup={'queued' if up_ok else 'FAILED'}")
        print("Важно: queued означает только постановку сообщения в очередь Windows; "
              "это не доказывает, что игра обработала клавишу.")

    def main() -> None:
        parser = argparse.ArgumentParser(description="Проверка захвата/ввода для свернутого окна Minecraft")
        parser.add_argument("--window-title", default="Minecraft", help="часть заголовка окна")
        parser.add_argument("--output", default="background_probe.png")
        parser.add_argument("--test-key", default=None,
                            help="необязательно отправить одну букву через PostMessage; M обычно переключает музыку")
        parser.add_argument("--repeat-seconds", type=float, default=1.5,
                            help="пауза перед вторым кадром для проверки, меняется ли картинка")
        args = parser.parse_args()

        matches = list_windows(args.window_title)
        if not matches:
            raise SystemExit(f"Не найдено видимое окно с заголовком, содержащим: {args.window_title!r}")
        if len(matches) > 1:
            print("Найдено несколько окон:")
            for i, (hwnd, title) in enumerate(matches):
                print(f"  {i}: hwnd=0x{hwnd:X} title={title!r}")
            print("Используется первое совпадение; уточни --window-title, если это не Minecraft.")
        hwnd, title = matches[0]
        minimized = bool(user32.IsIconic(hwnd))
        print(f"Окно: {title}")
        print(f"HWND: 0x{hwnd:X}")
        print(f"Свернуто: {'ДА' if minimized else 'НЕТ'}")
        print("Метод захвата: Win32 PrintWindow(PW_RENDERFULLCONTENT)")

        frame, api_ok = capture_printwindow(hwnd)
        out = Path(args.output).resolve()
        if not cv2.imwrite(str(out), frame):
            raise SystemExit(f"Не удалось сохранить изображение: {out}")
        q = pixel_quality(frame)
        print(f"PrintWindow вернул: {'TRUE' if api_ok else 'FALSE'}")
        print(f"Качество кадра (эвристика): useful={q['useful']}, "
              f"stddev={q['stddev']:.2f}, non_dark={q['non_dark_ratio']:.3%}")
        print(f"Снимок сохранён: {out}")
        if not q["useful"]:
            print("ВЫВОД: кадр похож на пустой/чёрный. Такой захват нельзя использовать для игрового зрения.")
        elif minimized:
            print("ВЫВОД: получен непустой кадр, но нужно проверить, обновляется ли он.")
        else:
            print("ВЫВОД: PrintWindow вернул непустой кадр в не свернутом состоянии.")

        if args.repeat_seconds > 0:
            time.sleep(min(args.repeat_seconds, 10.0))
            frame2, api_ok2 = capture_printwindow(hwnd)
            out2 = out.with_name(out.stem + "_after" + out.suffix)
            cv2.imwrite(str(out2), frame2)
            diff_ratio = float(np.mean(np.any(frame2 != frame, axis=2)))
            q2 = pixel_quality(frame2)
            print(f"Второй кадр сохранён: {out2}")
            print(f"Изменившиеся пиксели между кадрами: {diff_ratio:.3%}; "
                  f"второй кадр useful={q2['useful']}; PrintWindow={'TRUE' if api_ok2 else 'FALSE'}")
            if minimized and diff_ratio < 0.001:
                print("ВНИМАНИЕ: за интервал кадр почти не изменился. Он может быть stale/замороженным; "
                      "сверь оба PNG и проверь, продолжает ли падать фигура в игре.")

        if args.test_key:
            print("Тест фонового ввода может изменить состояние игры. Он запускается только по явному запросу.")
            post_test_key(hwnd, args.test_key)

        print("Этот тест не включает фоновый режим в online_agent.py; он только проверяет совместимость Win32 API.")


if __name__ == "__main__":
    main()
