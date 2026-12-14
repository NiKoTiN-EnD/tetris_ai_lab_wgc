"""Screen capture and OpenCV vision for the Cristalix Tetris board.

The vision code is intentionally conservative: if it cannot identify exactly one
valid tetromino as the active piece, it returns an error and the controller must
not send any keys.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from tetris_core import HEIGHT, WIDTH, ROTATIONS, normalize


@dataclass(frozen=True)
class ROI:
    left: int
    top: int
    width: int
    height: int

    @classmethod
    def from_list(cls, values: list[int] | tuple[int, int, int, int]) -> "ROI":
        if len(values) != 4:
            raise ValueError("ROI must have [left, top, width, height]")
        roi = cls(*(int(v) for v in values))
        if roi.width <= 0 or roi.height <= 0:
            raise ValueError("ROI width and height must be positive")
        return roi

    def as_list(self) -> list[int]:
        return [self.left, self.top, self.width, self.height]


@dataclass
class ActivePiece:
    name: str
    rotation: int
    x: int
    y: int
    cells: tuple[tuple[int, int], ...]  # (column, row)
    rgb: tuple[int, int, int]


@dataclass
class BoardObservation:
    occupied: np.ndarray  # bool[20,10], includes the falling piece
    colors: np.ndarray    # uint8[20,10,3], RGB medians
    active: Optional[ActivePiece]
    locked_board: Optional[list[list[int]]]
    next_piece: Optional[str]
    debug_message: str



def load_config(path: str | Path = "screen_config.json") -> dict:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Не найден {config_path}. Сначала выполните: python calibrate_screen.py"
        )
    with config_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    data["board_roi"] = ROI.from_list(data["board_roi"])
    for key in ("preview_roi", "score_roi", "lines_roi"):
        if data.get(key):
            data[key] = ROI.from_list(data[key])
    return data


def save_config(config: dict, path: str | Path = "screen_config.json") -> None:
    serializable = dict(config)
    for key in ("board_roi", "preview_roi", "score_roi", "lines_roi"):
        value = serializable.get(key)
        if isinstance(value, ROI):
            serializable[key] = value.as_list()
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)


def _clip_roi(frame: np.ndarray, roi: ROI) -> np.ndarray:
    h, w = frame.shape[:2]
    x0 = max(0, roi.left)
    y0 = max(0, roi.top)
    x1 = min(w, roi.left + roi.width)
    y1 = min(h, roi.top + roi.height)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"ROI {roi} is outside captured screen {w}x{h}")
    return frame[y0:y1, x0:x1]


def _cell_samples(board_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample the inner 50% of each grid cell; returns occupancy and RGB median."""
    h, w = board_image.shape[:2]
    cell_w = w / WIDTH
    cell_h = h / HEIGHT
    occupied = np.zeros((HEIGHT, WIDTH), dtype=bool)
    colors = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    for row in range(HEIGHT):
        for col in range(WIDTH):
            x0 = int(round((col + 0.25) * cell_w))
            x1 = int(round((col + 0.75) * cell_w))
            y0 = int(round((row + 0.25) * cell_h))
            y1 = int(round((row + 0.75) * cell_h))
            patch = board_image[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            # OpenCV frame is BGR; store RGB for intuitive color distances.
            med_bgr = np.median(patch.reshape(-1, 3), axis=0)
            colors[row, col] = med_bgr[::-1].astype(np.uint8)
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1]
            val = hsv[:, :, 2]
            # Colored tetrominoes have saturation; the light/gray tiles are
            # detected by brightness. Empty playfield cells are nearly black.
            foreground = ((sat > 38) & (val > 45)) | (val > 112)
            occupied[row, col] = float(np.mean(foreground)) >= 0.18
    return occupied, colors


def _color_components(occupied: np.ndarray, colors: np.ndarray,
                       color_distance: float = 72.0) -> list[list[tuple[int, int]]]:
    """4-connected components of occupied cells with similar center colors."""
    seen: set[tuple[int, int]] = set()
    components: list[list[tuple[int, int]]] = []
    for row in range(HEIGHT):
        for col in range(WIDTH):
            if not occupied[row, col] or (row, col) in seen:
                continue
            queue = [(row, col)]
            seen.add((row, col))
            component: list[tuple[int, int]] = []
            while queue:
                r, c = queue.pop()
                component.append((c, r))
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if not (0 <= nr < HEIGHT and 0 <= nc < WIDTH):
                        continue
                    if not occupied[nr, nc] or (nr, nc) in seen:
                        continue
                    dist = float(np.linalg.norm(colors[r, c].astype(float) - colors[nr, nc].astype(float)))
                    if dist <= color_distance:
                        seen.add((nr, nc))
                        queue.append((nr, nc))
            components.append(component)
    return components


def _match_shape(cells: list[tuple[int, int]]) -> tuple[str, int, int, int] | None:
    if len(cells) != 4:
        return None
    min_x = min(x for x, _ in cells)
    min_y = min(y for _, y in cells)
    rel = normalize((x - min_x, y - min_y) for x, y in cells)
    for name, rotations in ROTATIONS.items():
        for rotation, shape in enumerate(rotations):
            if rel == shape:
                return name, rotation, min_x, min_y
    return None


def _piece_center(name: str, rotation: int, x: int, y: int) -> tuple[float, float]:
    """Center of all four logical cells, including cells above the visible board."""
    shape = ROTATIONS[name][rotation]
    return (
        float(np.mean([x + dx for dx, _ in shape])),
        float(np.mean([y + dy for _, dy in shape])),
    )


def _detect_top_clipped_piece(components: list[list[tuple[int, int]]],
                              colors: np.ndarray,
                              reference: ActivePiece,
                              expected_x: int | None = None) -> tuple[ActivePiece | None, str]:
    """Track a known piece when rotation or fast gravity clips cells above row 0.

    The expected horizontal destination can be supplied after a movement batch.
    We allow a wider horizontal displacement than the old tracker because the
    agent deliberately sends several A/D messages before reading the next WGC
    frame. Only 2-3 visible cells are accepted; one cell is too ambiguous.
    """
    anchor_x = reference.x if expected_x is None else int(expected_x)
    ref_cx, ref_cy = _piece_center(reference.name, reference.rotation,
                                   anchor_x, reference.y)
    possibilities: list[tuple[float, ActivePiece, int]] = []
    rotations = ROTATIONS[reference.name]

    for comp in components:
        if not (2 <= len(comp) <= 3):
            continue
        comp_set = set(comp)
        rgb_arr = np.mean([colors[cy, cx] for cx, cy in comp], axis=0)
        color_dist = float(np.linalg.norm(rgb_arr.astype(float) -
                                          np.asarray(reference.rgb, dtype=float)))
        if color_dist > 95.0:
            continue

        for rotation, shape in enumerate(rotations):
            shape_w = max(dx for dx, _ in shape) + 1
            for x0 in range(0, WIDTH - shape_w + 1):
                for y0 in range(-3, 0):
                    visible = {
                        (x0 + dx, y0 + dy)
                        for dx, dy in shape
                        if 0 <= y0 + dy < HEIGHT
                    }
                    if visible != comp_set:
                        continue

                    cx, cy = _piece_center(reference.name, rotation, x0, y0)
                    dx = abs(cx - ref_cx)
                    dy = abs(cy - ref_cy)
                    # A clipped piece can move horizontally in a batch and
                    # vertically under gravity before the next screenshot.
                    if dx > 7.0 or dy > 5.0:
                        continue

                    nrot = len(rotations)
                    steps = min((rotation - reference.rotation) % nrot,
                                (reference.rotation - rotation) % nrot)
                    score = 1.7 * dx + 0.35 * dy + color_dist / 95.0 + 0.08 * steps
                    candidate = ActivePiece(
                        name=reference.name,
                        rotation=rotation,
                        x=x0,
                        y=y0,
                        cells=tuple(sorted(visible, key=lambda p: (p[1], p[0]))),
                        rgb=tuple(int(v) for v in rgb_arr),
                    )
                    possibilities.append((score, candidate, len(visible)))

    if not possibilities:
        return None, "Не удалось однозначно сопоставить 2-3 видимые клетки частичной фигуры у верхней границы"

    possibilities.sort(key=lambda item: item[0])
    if len(possibilities) > 1 and abs(possibilities[1][0] - possibilities[0][0]) < 0.10:
        return None, "Неоднозначное частичное распознавание фигуры у верхней границы"

    score, active, visible_count = possibilities[0]
    return active, (f"tracked-partial={active.name} rot={active.rotation} "
                    f"x={active.x} y={active.y}; visible={visible_count}/4")


def detect_active_piece(occupied: np.ndarray, colors: np.ndarray,
                        reference: ActivePiece | None = None,
                        expected_x: int | None = None) -> tuple[ActivePiece | None, str]:
    candidates: list[ActivePiece] = []
    components = _color_components(occupied, colors)
    for comp in components:
        matched = _match_shape(comp)
        if matched is None:
            continue
        name, rotation, x, y = matched
        rgb_arr = np.mean([colors[cy, cx] for cx, cy in comp], axis=0)
        candidates.append(ActivePiece(
            name=name,
            rotation=rotation,
            x=x,
            y=y,
            cells=tuple(sorted(comp, key=lambda p: (p[1], p[0]))),
            rgb=tuple(int(v) for v in rgb_arr),
        ))

    if reference is not None:
        # Track the known active tetromino by shape, color, expected X and a
        # physically plausible downward Y drift. At higher Cristalix levels a
        # piece can fall several rows during one input batch; the old Manhattan
        # distance <= 5 filter incorrectly discarded that same active piece.
        anchor_x = reference.x if expected_x is None else int(expected_x)
        ref_cx, ref_cy = _piece_center(reference.name, reference.rotation,
                                       anchor_x, reference.y)
        tracked = []
        for candidate in candidates:
            if candidate.name != reference.name:
                continue
            color_dist = float(np.linalg.norm(np.asarray(candidate.rgb, dtype=float) -
                                              np.asarray(reference.rgb, dtype=float)))
            if color_dist > 95.0:
                continue
            cx, cy = _piece_center(candidate.name, candidate.rotation,
                                   candidate.x, candidate.y)
            dx = abs(cx - ref_cx)
            dy = cy - ref_cy
            # X may be a little short if the game drops a key-repeat event.
            # Y is allowed to move down by up to 15 rows during a fast action;
            # a small upward shift is allowed for game-specific rotation kicks.
            if dx > 7.0 or dy < -2.5 or dy > 15.0:
                continue
            score = (1.8 * dx + 0.30 * max(0.0, dy)
                     + 1.2 * max(0.0, -dy) + color_dist / 95.0)
            tracked.append((score, candidate, dx, dy))
        if tracked:
            tracked.sort(key=lambda item: item[0])
            # If two same-colour tetrominoes are equally plausible, fail closed.
            if len(tracked) > 1 and abs(tracked[1][0] - tracked[0][0]) < 0.08:
                return None, "Неоднозначно: найдено несколько одинаково вероятных положений активной фигуры"
            score, active, dx, dy = tracked[0]
            return active, (f"tracked={active.name} rot={active.rotation} "
                            f"x={active.x} y={active.y}; drift_y={dy:+.1f}; "
                            f"candidates={len(candidates)}")

        # If rotation clips cells above the top edge, allow the same expected-X
        # and gravity-aware tracking on the visible 2-3-cell subset.
        partial, message = _detect_top_clipped_piece(
            components, colors, reference, expected_x=expected_x
        )
        if partial is not None:
            return partial, message
        return None, message

    if not candidates:
        return None, "Не найдено отдельной цветовой компоненты из 4 клеток, совпадающей с тетромино"

    candidates.sort(key=lambda p: (p.y, p.x))
    if len(candidates) >= 2 and candidates[0].y == candidates[1].y:
        return None, "Неоднозначно: несколько возможных активных фигур на одной высоте"
    active = candidates[0]
    return active, f"active={active.name} rot={active.rotation} x={active.x} y={active.y}; candidates={len(candidates)}"


def detect_next_piece(frame: np.ndarray, preview_roi: ROI | None,
                      board_cell_px: float | None = None) -> str | None:
    if preview_roi is None:
        return None
    crop = _clip_roi(frame, preview_roi)
    # The caption is near-gray; a saturation threshold keeps its antialiased
    # pixels out while still detecting the colored pixel-art blocks.
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 55)).astype(np.uint8) * 255
    # Remove isolated antialiasing pixels and close tiny gaps between beveled blocks.
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    ys, xs = np.where(mask > 0)
    if len(xs) < 40:
        return None
    bx0, bx1 = int(xs.min()), int(xs.max()) + 1
    by0, by1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = bx1 - bx0, by1 - by0

    best_by_piece: dict[str, float] = {}
    for name, rotations in ROTATIONS.items():
        piece_best = float("-inf")
        for shape in rotations:
            grid_w = max(x for x, _ in shape) + 1
            grid_h = max(y for _, y in shape) + 1
            pitch_x = bw / grid_w
            pitch_y = bh / grid_h
            if not (0.72 <= pitch_x / max(1e-6, pitch_y) <= 1.28):
                continue
            cell_scores: dict[tuple[int, int], float] = {}
            for row in range(grid_h):
                for col in range(grid_w):
                    # Sample the center half of the proposed preview cell.
                    sx0 = int(round(bx0 + (col + 0.25) * pitch_x))
                    sx1 = int(round(bx0 + (col + 0.75) * pitch_x))
                    sy0 = int(round(by0 + (row + 0.25) * pitch_y))
                    sy1 = int(round(by0 + (row + 0.75) * pitch_y))
                    patch = mask[max(0, sy0):min(mask.shape[0], sy1),
                                 max(0, sx0):min(mask.shape[1], sx1)]
                    cell_scores[(col, row)] = float(np.mean(patch > 0)) if patch.size else 0.0
            shape_cells = set(shape)
            expected = [cell_scores[(x, y)] for x, y in shape]
            empty = [v for pos, v in cell_scores.items() if pos not in shape_cells]
            expected_mean = float(np.mean(expected))
            empty_mean = float(np.mean(empty)) if empty else 0.0
            score = expected_mean - 0.8 * empty_mean
            if expected_mean >= 0.24 and score > piece_best:
                piece_best = score
        if piece_best > float("-inf"):
            best_by_piece[name] = piece_best

    if not best_by_piece:
        return None
    ranked = sorted(best_by_piece.items(), key=lambda item: item[1], reverse=True)
    best_name, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    # Do not convert an ambiguous preview into a confident queue assertion.
    # The planner then evaluates all seven possible next pieces instead.
    if best_score < 0.30 or best_score - second_score < 0.10:
        return None
    return best_name


def observe_frame(frame: np.ndarray, board_roi: ROI, preview_roi: ROI | None = None,
                  reference: ActivePiece | None = None,
                  expected_x: int | None = None) -> BoardObservation:
    board_img = _clip_roi(frame, board_roi)
    occupied, colors = _cell_samples(board_img)
    active, message = detect_active_piece(
        occupied, colors, reference=reference, expected_x=expected_x
    )
    locked: list[list[int]] | None = None
    if active is not None:
        locked_arr = occupied.astype(np.uint8)
        for col, row in active.cells:
            locked_arr[row, col] = 0
        locked = locked_arr.tolist()
    next_piece = detect_next_piece(frame, preview_roi)
    return BoardObservation(occupied, colors, active, locked, next_piece, message)


def draw_debug(frame: np.ndarray, board_roi: ROI, obs: BoardObservation,
               target: tuple[int, int] | None = None) -> np.ndarray:
    out = frame.copy()
    x0, y0, w, h = board_roi.as_list()
    for c in range(WIDTH + 1):
        x = int(round(x0 + c * w / WIDTH))
        cv2.line(out, (x, y0), (x, y0 + h), (80, 80, 80), 1)
    for r in range(HEIGHT + 1):
        y = int(round(y0 + r * h / HEIGHT))
        cv2.line(out, (x0, y), (x0 + w, y), (80, 80, 80), 1)
    for r in range(HEIGHT):
        for c in range(WIDTH):
            if obs.occupied[r, c]:
                xa = int(x0 + c * w / WIDTH)
                ya = int(y0 + r * h / HEIGHT)
                xb = int(x0 + (c + 1) * w / WIDTH)
                yb = int(y0 + (r + 1) * h / HEIGHT)
                cv2.rectangle(out, (xa + 2, ya + 2), (xb - 2, yb - 2), (0, 170, 255), 1)
    if obs.active:
        for c, r in obs.active.cells:
            xa = int(x0 + c * w / WIDTH)
            ya = int(y0 + r * h / HEIGHT)
            xb = int(x0 + (c + 1) * w / WIDTH)
            yb = int(y0 + (r + 1) * h / HEIGHT)
            cv2.rectangle(out, (xa + 2, ya + 2), (xb - 2, yb - 2), (0, 255, 0), 2)
    if target:
        cv2.putText(out, f"target rot={target[0]} x={target[1]}", (x0, max(20, y0 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return out
