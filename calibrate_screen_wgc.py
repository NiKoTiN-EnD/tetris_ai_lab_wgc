"""Calibrate ROIs against a WGC window frame (no monitor-coordinate mismatch)."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from capture_backend import WGCFrameSource
from vision import ROI, save_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate Tetris ROIs from a WGC window frame")
    parser.add_argument("--window-title", default="Minecraft", help="unique game-window title substring")
    parser.add_argument("--config", default="screen_config_wgc.json")
    parser.add_argument("--frame-out", default="wgc_calibration_frame.png")
    args = parser.parse_args()

    try:
        with WGCFrameSource(args.window_title) as capture:
            frame = capture.grab(fresh=False, timeout=5.0)
    except Exception as exc:
        raise SystemExit(f"WGC calibration failed: {exc}") from exc

    height, width = frame.shape[:2]
    print(f"Получен WGC-кадр окна: {width}x{height}")
    print("Окно должно быть восстановлено (не свёрнуто); перекрывать его другими окнами можно.")
    cv2.imwrite(args.frame_out, frame)
    print(f"Исходный кадр сохранён: {Path(args.frame_out).resolve()}")

    def select(title: str, optional: bool = False) -> ROI | None:
        result = cv2.selectROI(title, frame, showCrosshair=True, fromCenter=False)
        cv2.destroyAllWindows()
        x, y, w, h = map(int, result)
        if w <= 0 or h <= 0:
            if optional:
                return None
            raise SystemExit(f"Обязательная область не выбрана: {title}")
        return ROI(x, y, w, h)

    print("Выдели внутреннее поле 10x20 без рамки и боковых панелей; Enter подтверждает.")
    board = select("1/4 — игровое поле")
    assert board is not None
    ratio = board.width / board.height
    if not (0.42 <= ratio <= 0.58):
        print(f"Предупреждение: отношение ширины/высоты {ratio:.3f}; ожидалось около 0.5.")

    print("Выдели панель следующей фигуры. Это обязательная область, если нужна lookahead-стратегия.")
    preview = select("2/4 — следующая фигура", optional=False)
    assert preview is not None
    print("Необязательно: выдели только цифры счёта или нажми C.")
    score = select("3/4 — счёт (необязательно)", optional=True)
    print("Необязательно: выдели только цифру линий или нажми C.")
    lines = select("4/4 — линии (необязательно)", optional=True)

    config = {
        "capture_backend": "wgc",
        "capture_window_title": args.window_title,
        "capture_frame_size": [int(width), int(height)],
        "roi_coordinates": "window_frame",
        "board_roi": board.as_list(),
        "preview_roi": preview.as_list() if preview else None,
        "score_roi": score.as_list() if score else None,
        "lines_roi": lines.as_list() if lines else None,
        "board_cols": 10,
        "board_rows": 20,
        "key_hold_seconds": 0.055,
        "key_gap_seconds": 0.12,
        "spawn_wait_seconds": 2.5,
        "score_model_path": "score_model.json",
    }
    save_config(config, args.config)
    print(f"WGC-калибровка сохранена: {Path(args.config).resolve()}")
    print(f"Поле={config['board_roi']}; следующая фигура={config['preview_roi']}")
    print("Эта конфигурация использует координаты внутри кадра Minecraft, а не координаты монитора.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
