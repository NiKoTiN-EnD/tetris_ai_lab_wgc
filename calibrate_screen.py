"""Interactive screen calibration. Select the playfield, then next-piece preview."""
from __future__ import annotations

import argparse
import time

import cv2
import mss
import numpy as np

from vision import ROI, save_config
from input_controller import focus_game_window


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Cristalix Tetris screen regions")
    parser.add_argument("--monitor", type=int, default=1,
                        help="mss monitor number (1 = primary monitor, 0 = virtual desktop)")
    parser.add_argument("--config", default="screen_config.json")
    parser.add_argument("--window-title", default="Minecraft",
                        help="game-window title substring, e.g. Minecraft or Cristalix; empty skips activation")
    parser.add_argument("--start-delay", type=float, default=3.0,
                        help="seconds to wait for manual focus when --window-title is empty")
    args = parser.parse_args()

    if args.window_title and not focus_game_window(args.window_title):
        raise SystemExit(f"Не удалось найти/активировать окно '{args.window_title}'. "
                         "Проверь заголовок или передай --window-title ''.")
    if not args.window_title:
        print(f"Переключись на окно игры сейчас; снимок экрана через {args.start_delay:.1f} сек...")
        time.sleep(max(0.0, args.start_delay))
    with mss.mss() as sct:
        if args.monitor < 0 or args.monitor >= len(sct.monitors):
            raise SystemExit(f"Monitor {args.monitor} not available. Available: 0..{len(sct.monitors)-1}")
        monitor = sct.monitors[args.monitor]
        # mss numpy screenshots are BGRA; OpenCV expects BGR.
        frame = np.asarray(sct.grab(monitor))[:, :, :3].copy()

    print("Выбери ВНУТРЕННЮЮ область игрового поля: от внутреннего левого верхнего угла до внутреннего правого нижнего.")
    print("Не включай рамку, счётчик или боковую панель. Нажми ENTER/SPACE для подтверждения или C для отмены.")
    board = cv2.selectROI("1/4 — выдели поле 10x20", frame, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    bx, by, bw, bh = map(int, board)
    if bw <= 0 or bh <= 0:
        raise SystemExit("Выделение игрового поля отменено.")
    if not (0.42 <= bw / bh <= 0.58):
        print(f"Предупреждение: отношение ширины к высоте {bw/bh:.3f}; для поля 10x20 ожидается примерно 0.5. "
              "Проверь, что выделил всё поле, а не только часть.")
    print("Теперь выдели панель 'Следующая' СПРАВА: можно включить заголовок и немного пустого поля.")
    preview = cv2.selectROI("2/4 — выдели область следующей фигуры", frame,
                            showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    px, py, pw, ph = map(int, preview)

    print("Необязательно: выдели только цифры текущего СЧЁТА. ENTER/SPACE подтвердить; C/пустая область — пропустить.")
    score = cv2.selectROI("3/4 — цифры счёта (необязательно)", frame,
                          showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    sx, sy, sw, sh = map(int, score)

    print("Необязательно: выдели только цифру количества ЛИНИЙ. ENTER/SPACE подтвердить; C/пустая область — пропустить.")
    lines = cv2.selectROI("4/4 — цифры линий (необязательно)", frame,
                          showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    lx, ly, lw, lh = map(int, lines)

    config = {
        "monitor": args.monitor,
        "board_roi": ROI(bx, by, bw, bh).as_list(),
        "preview_roi": ROI(px, py, pw, ph).as_list() if pw > 0 and ph > 0 else None,
        "score_roi": ROI(sx, sy, sw, sh).as_list() if sw > 0 and sh > 0 else None,
        "lines_roi": ROI(lx, ly, lw, lh).as_list() if lw > 0 and lh > 0 else None,
        "board_cols": 10,
        "board_rows": 20,
        "key_hold_seconds": 0.055,
        "key_gap_seconds": 0.12,
        "spawn_wait_seconds": 2.5,
    }
    save_config(config, args.config)
    print(f"Калибровка сохранена: {args.config}")
    print(f"Поле: {config['board_roi']}; следующая фигура: {config['preview_roi']}")
    print(f"OCR области: счёт={config['score_roi']}, линии={config['lines_roi']}")
    print("Следом запусти: python online_agent.py --dry-run")


if __name__ == "__main__":
    main()
