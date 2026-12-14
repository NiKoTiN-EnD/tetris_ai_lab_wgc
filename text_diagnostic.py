"""Text-only diagnostic for Cristalix Tetris vision and planned placement.

Captures one frame, detects the current/next piece, and prints the current and
predicted 10x20 boards as plain text. It never sends keyboard input.
"""
from __future__ import annotations

import argparse
import time

import mss
import numpy as np

from input_controller import focus_game_window
from tetris_core import (
    HEIGHT, WIDTH, BOARD_QUALITY_WEIGHT, NEXT_PIECE_LOOKAHEAD_WEIGHT,
    LOOKAHEAD_CANDIDATE_LIMIT, best_move, drop_and_lock,
    board_features, _placement_candidates, prefer_hole_safe_candidates,
)
from vision import load_config, observe_frame


def holes_and_heights(board: list[list[int]] | np.ndarray):
    arr = np.asarray(board, dtype=np.uint8)
    holes: list[tuple[int, int]] = []
    heights: list[int] = []
    for x in range(WIDTH):
        filled_rows = np.flatnonzero(arr[:, x])
        if len(filled_rows) == 0:
            heights.append(0)
            continue
        top = int(filled_rows[0])
        heights.append(HEIGHT - top)
        for y in range(top + 1, HEIGHT):
            if arr[y, x] == 0:
                holes.append((x, y))
    return holes, heights


def print_board(title: str, board, active_cells=(), mark_holes: bool = False) -> None:
    arr = np.asarray(board, dtype=np.uint8)
    holes, _ = holes_and_heights(arr)
    hole_set = set(holes)
    active_set = set(active_cells)
    print(f"\n{title}")
    print("    " + "".join(str(x) for x in range(WIDTH)))
    for y in range(HEIGHT):
        chars = []
        for x in range(WIDTH):
            if (x, y) in active_set:
                chars.append("A")
            elif arr[y, x]:
                chars.append("#")
            elif mark_holes and (x, y) in hole_set:
                chars.append("o")
            else:
                chars.append(".")
        print(f"{y:02d} |" + "".join(chars) + "|")
    print("    " + "".join(str(x) for x in range(WIDTH)))


def describe_candidates(board, piece: str, start_y: int, next_piece: str | None):
    candidates = list(_placement_candidates(board, piece, start_y=start_y))
    candidates = prefer_hole_safe_candidates(board, candidates)
    candidates.sort(key=lambda c: c[5] + BOARD_QUALITY_WEIGHT * c[6], reverse=True)
    rows = []
    for idx, (rotation, x, new_board, cleared, distance, gain, safety) in enumerate(candidates):
        immediate = gain + BOARD_QUALITY_WEIGHT * safety
        considered = next_piece is None or idx < LOOKAHEAD_CANDIDATE_LIMIT
        if next_piece is not None and considered:
            future = [
                next_gain + BOARD_QUALITY_WEIGHT * next_safety
                for _, _, _, _, _, next_gain, next_safety
                in prefer_hole_safe_candidates(
                    new_board, list(_placement_candidates(new_board, next_piece))
                )
            ]
            value = immediate + NEXT_PIECE_LOOKAHEAD_WEIGHT * max(future) if future else immediate - 100.0
        else:
            value = immediate if next_piece is None else float("-inf")
        holes, _ = holes_and_heights(new_board)
        rows.append({
            "rotation": rotation, "x": x, "lines": cleared,
            "drop": distance, "score": gain, "holes": len(holes),
            "value": value, "considered": considered,
            "board": new_board,
        })
    rows.sort(key=lambda r: r["value"], reverse=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Print a text-only Tetris state report; never sends keys")
    parser.add_argument("--config", default="screen_config.json")
    parser.add_argument("--window-title", default="Minecraft")
    parser.add_argument("--start-delay", type=float, default=5.0)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.window_title:
        if not focus_game_window(args.window_title):
            raise SystemExit(
                f"Не удалось найти/активировать окно '{args.window_title}'. "
                "Попробуй --window-title \"\" и ручное переключение."
            )
    else:
        print(f"Переключись в окно игры; снимок через {args.start_delay:.1f} сек...")
        time.sleep(max(0.0, args.start_delay))

    with mss.mss() as sct:
        monitor_id = int(config.get("monitor", 1))
        if monitor_id >= len(sct.monitors):
            raise SystemExit(f"Монитор {monitor_id} не найден.")
        frame = np.asarray(sct.grab(sct.monitors[monitor_id]))[:, :, :3].copy()

    obs = observe_frame(frame, config["board_roi"], config.get("preview_roi"))
    print("=== TEXT-ONLY TETRIS STATE REPORT ===")
    print("Управление клавиатурой: НЕ ИСПОЛЬЗУЕТСЯ")
    print(f"Распознавание: {obs.debug_message}")
    print(f"Следующая фигура: {obs.next_piece or 'не распознана'}")
    if obs.active is None or obs.locked_board is None:
        print("ОШИБКА: активная фигура или закреплённое поле не распознаны.")
        print("Проверь калибровку и сделай новый отчёт, когда фигура целиком видна.")
        raise SystemExit(2)

    active_cells = obs.active.cells
    print(f"Текущая фигура: {obs.active.name}; rotation={obs.active.rotation}; "
          f"x={obs.active.x}; y={obs.active.y}; cells={list(active_cells)}")
    print_board("ТЕКУЩЕЕ ИЗОБРАЖЕНИЕ (A=активная фигура, #=закреплённые блоки)",
                obs.locked_board, active_cells=active_cells)
    before_holes, before_heights = holes_and_heights(obs.locked_board)
    print(f"Закреплённое поле: holes={len(before_holes)}; координаты x,y={before_holes}; "
          f"высоты столбцов x=0..9={before_heights}")

    next_piece = obs.next_piece
    move = best_move(obs.locked_board, obs.active.name, next_piece, start_y=obs.active.y)
    if move is None:
        print("ОШИБКА: решатель не нашёл допустимого размещения.")
        raise SystemExit(3)

    print("\nВЫБРАННЫЙ ПЛАН")
    print(f"piece={obs.active.name}; rot={move.rotation}; x={move.x}; "
          f"lines={move.lines_cleared}; hard_drop={move.drop_distance}; "
          f"estimated_score={move.score_gain}; value={move.value:.3f}")

    predicted = drop_and_lock(obs.locked_board, obs.active.name, move.x,
                              move.rotation, start_y=obs.active.y)
    if predicted is None:
        print("ОШИБКА: симуляция выбранного размещения вернула top-out/invalid.")
        raise SystemExit(4)
    predicted_board, predicted_lines, predicted_drop = predicted
    after_holes, after_heights = holes_and_heights(predicted_board)
    features = board_features(predicted_board)
    print_board("ПОЛЕ ПОСЛЕ ПРЕДСКАЗАННОГО СБРОСА (o=пустые клетки ниже блока)",
                predicted_board, mark_holes=True)
    print(f"После хода: lines_cleared={predicted_lines}; hard_drop={predicted_drop}; "
          f"holes={len(after_holes)}; координаты holes x,y={after_holes}; "
          f"высоты столбцов x=0..9={after_heights}; features={features}")

    # Explain why the selected move may temporarily create holes: the current
    # planner scores the best placement for the known next piece as a one-ply lookahead.
    if next_piece:
        future_candidates = list(_placement_candidates(predicted_board, next_piece))
        future_candidates = prefer_hole_safe_candidates(predicted_board, future_candidates)
        future_candidates.sort(
            key=lambda c: c[5] + BOARD_QUALITY_WEIGHT * c[6], reverse=True
        )
        print(f"\nПРОГНОЗ СЛЕДУЮЩЕГО ХОДА (фигура {next_piece})")
        if future_candidates:
            (f_rot, f_x, future_board, f_lines, f_drop,
             f_gain, f_safety) = future_candidates[0]
            future_holes, future_heights = holes_and_heights(future_board)
            future_features = board_features(future_board)
            future_value = f_gain + BOARD_QUALITY_WEIGHT * f_safety
            print(f"rot={f_rot}; x={f_x}; lines={f_lines}; hard_drop={f_drop}; "
                  f"estimated_score={f_gain}; holes_after_next={len(future_holes)}; "
                  f"coordinates={future_holes}; future_value={future_value:.3f}")
            print_board("ПОЛЕ ПОСЛЕ ПРОГНОЗИРУЕМОГО СЛЕДУЮЩЕГО ХОДА",
                        future_board, mark_holes=True)
            print(f"Следующее поле: features={future_features}; "
                  f"высоты столбцов={future_heights}")
        else:
            print("Для следующей фигуры нет допустимого размещения.")

    print("\nАЛЬТЕРНАТИВНЫЕ ВАРИАНТЫ (первые 12 по внутренней оценке)")
    print("rot x lines drop score holes value included_in_lookahead")
    candidates = describe_candidates(obs.locked_board, obs.active.name, obs.active.y, next_piece)
    for row in candidates[:12]:
        val = "-" if row["value"] == float("-inf") else f"{row['value']:.2f}"
        print(f"{row['rotation']:>3} {row['x']:>2} {row['lines']:>5} {row['drop']:>4} "
              f"{row['score']:>5} {row['holes']:>5} {val:>8} {str(row['considered']):>22}")

    print("\nСкопируй весь текст от === TEXT-ONLY ... до конца и отправь в чат.")
    print("Примечание: holes определены как пустые клетки, под которыми в том же столбце есть блок.")


if __name__ == "__main__":
    main()
