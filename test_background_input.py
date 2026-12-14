"""Send one harmless M key to a non-foreground, restored Minecraft window.

Run while the game window is restored but covered by another app. M toggles
music in the user's game. This checks whether the game processes WM_KEY*; it
must not be treated as proof until the music state visibly changes.
"""
from __future__ import annotations

import argparse
import time

from input_controller import WindowMessageInputController


def main() -> int:
    parser = argparse.ArgumentParser(description="Test background WM_KEY input to the game window")
    parser.add_argument("--window-title", default="Minecraft")
    parser.add_argument("--key", default="m", choices=["m"], help="M toggles the game's music")
    parser.add_argument("--delay", type=float, default=2.0,
                        help="seconds to let you put another app in foreground")
    args = parser.parse_args()

    controller = WindowMessageInputController(args.window_title, hold_seconds=0.08, gap_seconds=0.15)
    print(f"Целевое окно: {controller.title} (HWND=0x{controller.hwnd:X})")
    print("Через 2 секунды отправлю M только в очередь окна игры.")
    print("Убедись, что Minecraft восстановлен, но перекрыт PyCharm/браузером.")
    time.sleep(max(0.0, args.delay))
    controller.tap(args.key)
    print("Сообщения WM_KEYDOWN/WM_KEYUP отправлены.")
    print("Проверь: музыка действительно переключилась, хотя Minecraft не был активным окном?")
    print("Постановка сообщений в очередь сама по себе не доказывает обработку игрой.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
