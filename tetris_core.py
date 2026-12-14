"""A small, self-contained Tetris simulator and heuristic placement agent.

The simulator is intentionally independent from any external game client.
Each action places one whole tetromino (rotation + horizontal position + hard drop).
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Iterable

WIDTH = 10
HEIGHT = 20

# Provisional score model inferred from the supplied in-game screenshot:
# at level 1, a single line appears consistent with 100 points, while a hard
# drop appears to award 2 points per row traversed. These values are easy to
# change after an in-game calibration.
LINE_CLEAR_POINTS = (0, 100, 300, 500, 800)
HARD_DROP_POINTS_PER_CELL = 2
# Survival features are expressed in approximate in-game-point units so that
# hard-drop/line rewards cannot trivially overwhelm dangerous board states.
BOARD_QUALITY_WEIGHT = 1.0
NEXT_PIECE_LOOKAHEAD_WEIGHT = 0.40
# Approximate action cost in score units: each W press consumes a gravity tick
# fraction and a verification opportunity, which matters at high Cristalix levels.
ROTATION_ACTION_COST = 3.0
# Keep the historical name for text_diagnostic.py compatibility. The planner
# now evaluates every legal current-piece placement, not only the top three.
LOOKAHEAD_CANDIDATE_LIMIT = 5  # compact beam for known-preview lookahead

# Coordinates are (x, y), with y increasing downwards.
BASE_SHAPES: dict[str, tuple[tuple[int, int], ...]] = {
    "I": ((0, 1), (1, 1), (2, 1), (3, 1)),
    "O": ((0, 0), (1, 0), (0, 1), (1, 1)),
    "T": ((1, 0), (0, 1), (1, 1), (2, 1)),
    "S": ((1, 0), (2, 0), (0, 1), (1, 1)),
    "Z": ((0, 0), (1, 0), (1, 1), (2, 1)),
    "J": ((0, 0), (0, 1), (1, 1), (2, 1)),
    "L": ((2, 0), (0, 1), (1, 1), (2, 1)),
}
PIECE_NAMES = tuple(BASE_SHAPES.keys())
Board = list[list[int]]
Shape = tuple[tuple[int, int], ...]


def normalize(shape: Iterable[tuple[int, int]]) -> Shape:
    cells = tuple(shape)
    min_x = min(x for x, _ in cells)
    min_y = min(y for _, y in cells)
    return tuple(sorted((x - min_x, y - min_y) for x, y in cells))


def rotate_clockwise(shape: Shape) -> Shape:
    # Screen coordinates: x grows right and y grows down. This transform is
    # visually clockwise, matching the game's W rotation assumption.
    return normalize((-y, x) for x, y in shape)


def make_rotations(shape: Shape) -> tuple[Shape, ...]:
    rotations: list[Shape] = []
    current = normalize(shape)
    for _ in range(4):
        if current not in rotations:
            rotations.append(current)
        current = rotate_clockwise(current)
    return tuple(rotations)


ROTATIONS = {name: make_rotations(shape) for name, shape in BASE_SHAPES.items()}


def empty_board() -> Board:
    return [[0 for _ in range(WIDTH)] for _ in range(HEIGHT)]


def collides(board: Board, shape: Shape, x0: int, y0: int) -> bool:
    for dx, dy in shape:
        x, y = x0 + dx, y0 + dy
        if x < 0 or x >= WIDTH or y >= HEIGHT:
            return True
        if y >= 0 and board[y][x]:
            return True
    return False


def drop_and_lock(board: Board, piece: str, x0: int, rotation: int,
                  start_y: int | None = None) -> tuple[Board, int, int] | None:
    """Return (new_board, cleared_lines, hard_drop_distance), or None on top-out.

    start_y=None models a piece dropping from the spawn row (offline simulator).
    Supplying start_y models the remaining hard-drop distance from the observed
    current top row (screen-based agent).
    """
    rotations = ROTATIONS[piece]
    shape = rotations[rotation % len(rotations)]
    shape_width = max(x for x, _ in shape) + 1
    x0 = max(0, min(int(x0), WIDTH - shape_width))

    spawn_y = -max(y for _, y in shape) - 1
    y0 = spawn_y if start_y is None else int(start_y)
    if collides(board, shape, x0, y0):
        return None
    drop_start_y = y0
    while not collides(board, shape, x0, y0 + 1):
        y0 += 1
    hard_drop_distance = y0 - drop_start_y

    result = [row[:] for row in board]
    for dx, dy in shape:
        x, y = x0 + dx, y0 + dy
        if y < 0:
            return None
        result[y][x] = 1

    remaining = [row for row in result if not all(row)]
    cleared = HEIGHT - len(remaining)
    result = [[0 for _ in range(WIDTH)] for _ in range(cleared)] + remaining
    return result, cleared, hard_drop_distance


# Compact row-bit representation used by the online planner.  It keeps the
# public Board API unchanged while avoiding thousands of Python cell operations
# during two-ply candidate evaluation.
_FULL_ROW = (1 << WIDTH) - 1
_ROW_INNER_MASK = (1 << (WIDTH - 1)) - 1
_HEIGHT_MASK = (1 << HEIGHT) - 1
_LOW_BIT_INDEX = [0] * (1 << WIDTH)
for _x in range(WIDTH):
    _LOW_BIT_INDEX[1 << _x] = _x
_SMALL_COUNTS = tuple(value.bit_count() for value in range(1 << 5))
_SMALL_POSITION_SUMS = tuple(
    sum(index for index in range(5) if value & (1 << index))
    for value in range(1 << 5)
)


def _rows_from_board(board: Board) -> tuple[int, ...]:
    """Convert a public 20x10 board to 10-bit row masks."""
    return tuple(
        sum((1 << x) for x, value in enumerate(row) if value)
        for row in board
    )


def _board_from_rows(rows: tuple[int, ...]) -> Board:
    return [[(row >> x) & 1 for x in range(WIDTH)] for row in rows]


def _shape_row_masks(piece: str, rotation: int):
    """Return (width, height, ((dy, row_mask), ...)) for a normalized shape."""
    shape = ROTATIONS[piece][rotation]
    width = max(x for x, _ in shape) + 1
    height = max(y for _, y in shape) + 1
    grouped: dict[int, int] = {}
    for dx, dy in shape:
        grouped[dy] = grouped.get(dy, 0) | (1 << dx)
    return width, height, tuple(sorted(grouped.items()))


_SHAPE_ROW_MASKS = {
    name: tuple(_shape_row_masks(name, rotation) for rotation in range(len(ROTATIONS[name])))
    for name in PIECE_NAMES
}


def _collides_rows(rows: tuple[int, ...], shape_rows, x0: int, y0: int) -> bool:
    width, _height, row_masks = shape_rows
    if x0 < 0 or x0 + width > WIDTH:
        return True
    for dy, mask in row_masks:
        y = y0 + dy
        if y >= HEIGHT:
            return True
        if y >= 0 and (rows[y] & (mask << x0)):
            return True
    return False


def _drop_lock_rows(rows: tuple[int, ...], piece: str, x0: int,
                    rotation: int, start_y: int | None = None):
    """Bit-mask version of drop_and_lock; returns (rows, lines, distance)."""
    shape_rows = _SHAPE_ROW_MASKS[piece][rotation % len(_SHAPE_ROW_MASKS[piece])]
    _width, height, row_masks = shape_rows
    y0 = -height if start_y is None else int(start_y)
    if _collides_rows(rows, shape_rows, int(x0), y0):
        return None
    drop_start_y = y0
    while not _collides_rows(rows, shape_rows, int(x0), y0 + 1):
        y0 += 1

    if any(y0 + dy < 0 for dy, _mask in row_masks):
        return None

    updated = list(rows)
    for dy, mask in row_masks:
        updated[y0 + dy] |= mask << int(x0)
    cleared = sum(1 for row in updated if row == _FULL_ROW)
    if cleared:
        updated = [0] * cleared + [row for row in updated if row != _FULL_ROW]
    return tuple(updated), cleared, y0 - drop_start_y


from functools import lru_cache


@lru_cache(maxsize=32768)
def _features_for_rows(rows: tuple[int, ...]) -> tuple[float, ...]:
    """Calculate all board features in one compact bit-mask pass."""
    columns = [0] * WIDTH  # bit y is set when cell (x, y) is occupied
    row_transitions = 0
    top_risk = 0

    for y, row in enumerate(rows):
        row &= _FULL_ROW
        row_transitions += ((row ^ (row >> 1)) & _ROW_INNER_MASK).bit_count()
        row_transitions += 1 if (row & 1) == 0 else 0
        row_transitions += 1 if (row & (1 << (WIDTH - 1))) == 0 else 0
        if y < 5:
            top_risk += (5 - y) * row.bit_count()
        bits = row
        while bits:
            bit = bits & -bits
            x = _LOW_BIT_INDEX[bit]
            columns[x] |= 1 << y
            bits ^= bit

    heights = [0] * WIDTH
    holes = 0
    hole_depth = 0
    column_transitions = 0
    for x, column in enumerate(columns):
        count = column.bit_count()
        if count:
            first_y = (column & -column).bit_length() - 1
            height = HEIGHT - first_y
            heights[x] = height
            holes += height - count

            chunk0 = column & 31
            chunk1 = (column >> 5) & 31
            chunk2 = (column >> 10) & 31
            chunk3 = (column >> 15) & 31
            positions_sum = (
                _SMALL_POSITION_SUMS[chunk0]
                + _SMALL_POSITION_SUMS[chunk1] + 5 * _SMALL_COUNTS[chunk1]
                + _SMALL_POSITION_SUMS[chunk2] + 10 * _SMALL_COUNTS[chunk2]
                + _SMALL_POSITION_SUMS[chunk3] + 15 * _SMALL_COUNTS[chunk3]
            )
            hole_depth += count * (HEIGHT - 1) - positions_sum - count * (count - 1) // 2

        # Initial ceiling is empty; floor is occupied.
        column_transitions += ((column ^ (column << 1)) & _HEIGHT_MASK).bit_count()
        if (column & (1 << (HEIGHT - 1))) == 0:
            column_transitions += 1

    aggregate_height = sum(heights)
    bumpiness = sum(abs(heights[x] - heights[x + 1]) for x in range(WIDTH - 1))
    max_height = max(heights, default=0)
    # Keep the stack balanced across the board. The previous evaluator only
    # minimized local bumpiness; it could therefore prefer placing the first
    # tetromino flush against a wall (one slope instead of two) and then stack
    # several pieces on that side. A small global centre-of-mass penalty breaks
    # this pathological edge preference while remaining symmetric left/right.
    center_of_mass_offset = (
        abs(sum((x - (WIDTH - 1) / 2.0) * height
                for x, height in enumerate(heights)) / aggregate_height)
        if aggregate_height else 0.0
    )

    wells = 0
    for x, height in enumerate(heights):
        left_height = HEIGHT if x == 0 else heights[x - 1]
        right_height = HEIGHT if x == WIDTH - 1 else heights[x + 1]
        depth = max(0, min(left_height, right_height) - height)
        wells += depth * (depth + 1) // 2

    return (
        float(aggregate_height), float(holes), float(hole_depth),
        float(bumpiness), float(max_height), float(row_transitions),
        float(column_transitions), float(wells), float(top_risk),
        float(center_of_mass_offset),
    )


def _evaluate_rows(rows: tuple[int, ...]) -> float:
    f = _features_for_rows(rows)
    penalty = (
        0.90 * f[0]
        + 42.0 * f[1]
        + 7.0 * f[2]
        + 1.70 * f[3]
        + 0.55 * f[5]
        + 1.10 * f[6]
        + 1.35 * f[7]
        + 2.40 * f[4]
        + 12.0 * f[8]
        + 3.00 * f[9]
    )
    # A linear height penalty is too forgiving when the stack reaches the
    # upper rows. Make ceiling pressure rise quadratically from height 14 so
    # the planner prefers a lower, line-clearing placement over adding another
    # block near spawn, even when the latter offers a few extra drop points.
    ceiling_pressure = max(0.0, float(f[4]) - 13.0)
    penalty += 3.5 * ceiling_pressure * ceiling_pressure
    return -float(penalty)


def board_features(board: Board) -> dict[str, float]:
    """Compute Tetris surface and cavity features using cached bit masks."""
    values = _features_for_rows(_rows_from_board(board))
    return {
        "aggregate_height": values[0],
        "holes": values[1],
        "hole_depth": values[2],
        "bumpiness": values[3],
        "max_height": values[4],
        "row_transitions": values[5],
        "column_transitions": values[6],
        "wells": values[7],
        "top_risk": values[8],
        "center_of_mass_offset": values[9],
    }


def evaluate_board(board: Board, lines_cleared: int = 0) -> float:
    """Return a survival potential in approximate score-point units."""
    del lines_cleared
    return _evaluate_rows(_rows_from_board(board))


@dataclass(frozen=True)
class Move:
    rotation: int
    x: int
    value: float
    lines_cleared: int
    drop_distance: int
    score_gain: int


def score_for_placement(lines_cleared: int, drop_distance: int) -> int:
    """Estimate game score: line-clear bonus + hard-drop distance bonus."""
    line_points = LINE_CLEAR_POINTS[min(max(lines_cleared, 0), 4)]
    return line_points + HARD_DROP_POINTS_PER_CELL * drop_distance


def _candidate_rows(rows: tuple[int, ...], piece: str,
                    start_y: int | None = None):
    baseline_safety = _evaluate_rows(rows)
    candidates = []
    for rotation, shape_rows in enumerate(_SHAPE_ROW_MASKS[piece]):
        width = shape_rows[0]
        for x in range(WIDTH - width + 1):
            outcome = _drop_lock_rows(rows, piece, x, rotation, start_y=start_y)
            if outcome is None:
                continue
            new_rows, cleared, distance = outcome
            gain = score_for_placement(cleared, distance)
            features = _features_for_rows(new_rows)
            safety_delta = _evaluate_rows(new_rows) - baseline_safety
            candidates.append((rotation, x, new_rows, cleared, distance,
                               gain, safety_delta, features[1]))
    return candidates


def _prefer_safe_row_candidates(rows: tuple[int, ...], candidates: list[tuple]):
    if not candidates:
        return candidates
    current_holes = _features_for_rows(rows)[1]
    safe = [candidate for candidate in candidates if candidate[7] <= current_holes]
    return safe if safe else candidates


@lru_cache(maxsize=32768)
def _can_spawn_at(rows: tuple[int, ...], piece: str, spawn_y: int) -> bool:
    """Whether the game's default orientation/column can enter at spawn_y.

    Cristalix observations show the new piece at x=4 for 2-3-wide shapes and
    x=3 for the 4-wide I. This is the right-biased centered spawn used here.
    The offline simulator keeps its hidden-above-board spawn model; the online
    agent passes spawn_y=0 to match the observed game.
    """
    shape_rows = _SHAPE_ROW_MASKS[piece][0]
    width, _height, row_masks = shape_rows
    spawn_x = (WIDTH - width + 1) // 2
    for dy, mask in row_masks:
        y = int(spawn_y) + dy
        if y >= HEIGHT:
            return False
        if y >= 0 and (rows[y] & (mask << spawn_x)):
            return False
    return True


def _filter_next_spawn_candidates(candidates: list[tuple], next_piece: str | None,
                                  next_spawn_y: int | None) -> list[tuple]:
    """Prefer placements with the broadest next-piece spawn safety.

    A preview classifier can occasionally confuse two tetrominoes. Therefore
    spawn safety is measured against all seven shapes first; the detected
    preview is only a tie-breaker, never a hard assumption about the queue.
    """
    if not candidates or next_spawn_y is None:
        return candidates

    assessed = [
        (sum(_can_spawn_at(candidate[2], name, int(next_spawn_y)) for name in PIECE_NAMES), candidate)
        for candidate in candidates
    ]
    best_count = max(count for count, _candidate in assessed)
    if best_count <= 0:
        return candidates
    safest = [candidate for count, candidate in assessed if count == best_count]

    # Do not let a single preview classification narrow the spawn-safe set:
    # if it is wrong, the real random next piece must still have room to enter.
    return safest


@lru_cache(maxsize=32768)
def _best_future_value(rows: tuple[int, ...], next_piece: str) -> float:
    """Best one-piece continuation value for a confidently detected preview."""
    future = _prefer_safe_row_candidates(rows, _candidate_rows(rows, next_piece))
    if not future:
        return -150.0
    return max(
        candidate[5] + BOARD_QUALITY_WEIGHT * candidate[6]
        for candidate in future
    )


def _placement_candidates(board: Board, piece: str, start_y: int | None = None):
    """Yield legal placements with score gain and delta board-safety potential."""
    rows = _rows_from_board(board)
    for rotation, x, new_rows, cleared, distance, gain, safety_delta, _holes in _candidate_rows(
        rows, piece, start_y=start_y
    ):
        yield (rotation, x, _board_from_rows(new_rows), cleared, distance, gain, safety_delta)


def prefer_hole_safe_candidates(board: Board, candidates: list[tuple]):
    """Keep placements that do not increase total holes when any are available."""
    if not candidates:
        return candidates
    current_holes = board_features(board)["holes"]
    safe = [candidate for candidate in candidates
            if board_features(candidate[2])["holes"] <= current_holes]
    return safe if safe else candidates


def best_move(board: Board, piece: str, next_piece: str | None = None,
              start_y: int | None = None,
              next_spawn_y: int | None = None,
              start_rotation: int = 0) -> Move | None:
    """Choose a score-aware move with bounded two-ply search and spawn safety.

    Every legal current placement is scored. A compact top-N beam is used only
    for the deeper known-next search; when the preview is unreadable, spawn
    safety is evaluated against all seven possible next tetrominoes instead of
    silently dropping lookahead altogether.
    """
    rows = _rows_from_board(board)
    candidates = _prefer_safe_row_candidates(
        rows, _candidate_rows(rows, piece, start_y=start_y)
    )
    if not candidates:
        return None

    candidates = _filter_next_spawn_candidates(candidates, next_piece, next_spawn_y)

    rotation_count = max(1, len(ROTATIONS[piece]))
    start_rotation = int(start_rotation) % rotation_count

    # Search all legal current placements, but spend the deeper lookahead only
    # when the preview classifier has returned a confident piece identity.
    # Include W-turn cost in the beam ranking too, otherwise a fast orientation
    # could be discarded before the action-cost term is evaluated below.
    if next_piece is not None and len(candidates) > LOOKAHEAD_CANDIDATE_LIMIT:
        candidates.sort(
            key=lambda candidate: (
                candidate[5] + BOARD_QUALITY_WEIGHT * candidate[6]
                - ROTATION_ACTION_COST * (
                    (int(candidate[0]) - start_rotation) % rotation_count
                )
            ),
            reverse=True,
        )
        candidates = candidates[:LOOKAHEAD_CANDIDATE_LIMIT]

    best = None
    best_value = float("-inf")
    for rotation, x, new_rows, cleared, distance, gain, safety_delta, _holes in candidates:
        clockwise_turns = (int(rotation) - start_rotation) % rotation_count
        action_cost = ROTATION_ACTION_COST * clockwise_turns
        value = float(gain) + BOARD_QUALITY_WEIGHT * safety_delta - action_cost
        if next_piece is not None:
            value += NEXT_PIECE_LOOKAHEAD_WEIGHT * _best_future_value(new_rows, next_piece)
        if value > best_value:
            best_value = value
            best = Move(rotation, x, value, cleared, distance, gain)
    return best


def _simulate_horizontal_route(rows: tuple[int, ...], shape_rows, start_x: int,
                               start_y: int, target_x: int,
                               gravity_rate: float = 0.0,
                               step_seconds: float = 0.0) -> int | None:
    """Return the predicted Y after sliding to target_x, or None if route blocks.

    Each A/D tap moves one column first; gravity is then advanced during the
    tap's hold/release interval. The 0.35-cell phase allowance accounts for
    unknown timing within Cristalix's discrete gravity tick. This is deliberately
    conservative: a route that would be blocked while falling is not considered
    reachable merely because the same path was clear at the spawn row.
    """
    direction = 0 if target_x == start_x else (1 if target_x > start_x else -1)
    x = int(start_x)
    y = int(start_y)
    steps = abs(int(target_x) - x)
    if not steps:
        return y

    gravity_rate = max(0.0, float(gravity_rate))
    step_seconds = max(0.0, float(step_seconds))
    elapsed = 0.0
    for _ in range(steps):
        next_x = x + direction
        if _collides_rows(rows, shape_rows, next_x, y):
            return None
        x = next_x

        elapsed += step_seconds
        if gravity_rate > 0.0 and step_seconds > 0.0:
            predicted_y = start_y + int(gravity_rate * elapsed + 0.35)
            while y < predicted_y:
                next_y = y + 1
                # Check every intervening row: checking only the final Y could
                # otherwise let the simulated piece pass straight through a block.
                if _collides_rows(rows, shape_rows, x, next_y):
                    return None
                y = next_y
    return y


def can_reach_position(board: Board, piece: str, start_x: int, start_y: int,
                       rotation: int, target_x: int,
                       gravity_rate: float = 0.0,
                       horizontal_step_seconds: float = 0.0,
                       max_horizontal_steps: int | None = None) -> bool:
    """Check one exact horizontal destination from the currently observed pose.

    Unlike :func:`best_reachable_move`, this does not choose a new destination.
    It simulates every same-direction cell step, including gravity between taps,
    then verifies that a legal drop still exists at ``target_x``. This is used
    by closed-loop input recovery so the controller can finish the original
    placement without switching directions or silently accepting an off-target
    drop.
    """
    if piece not in _SHAPE_ROW_MASKS:
        return False
    rotation %= len(_SHAPE_ROW_MASKS[piece])
    rows = _rows_from_board(board)
    shape_rows = _SHAPE_ROW_MASKS[piece][rotation]
    width = shape_rows[0]
    start_x = int(start_x)
    start_y = int(start_y)
    target_x = int(target_x)
    if not (0 <= start_x <= WIDTH - width and 0 <= target_x <= WIDTH - width):
        return False
    steps = abs(target_x - start_x)
    if max_horizontal_steps is not None and steps > max(0, int(max_horizontal_steps)):
        return False
    if _collides_rows(rows, shape_rows, start_x, start_y):
        return False
    route_y = _simulate_horizontal_route(
        rows, shape_rows, start_x, start_y, target_x,
        gravity_rate=max(0.0, float(gravity_rate)),
        step_seconds=max(0.0, float(horizontal_step_seconds)),
    )
    if route_y is None:
        return False
    return _drop_lock_rows(rows, piece, target_x, rotation, start_y=route_y) is not None


def best_reachable_move(board: Board, piece: str, next_piece: str | None,
                        start_x: int, start_y: int, rotation: int,
                        max_horizontal_steps: int | None = None,
                        gravity_rate: float = 0.0,
                        horizontal_step_seconds: float = 0.0,
                        next_spawn_y: int | None = None) -> Move | None:
    """Choose the best placement reachable from the observed pose before landing.

    ``max_horizontal_steps`` is a timing budget derived from measured gravity
    and input latency. When gravity timing is supplied, every intermediate A/D
    step is also simulated at its predicted Y, so a route cannot pass through a
    stack merely because it was clear at the piece's earlier height.
    """
    rows = _rows_from_board(board)
    rotation %= len(ROTATIONS[piece])
    shape_rows = _SHAPE_ROW_MASKS[piece][rotation]
    width = shape_rows[0]
    start_x = int(start_x)
    start_y = int(start_y)
    if _collides_rows(rows, shape_rows, start_x, start_y):
        return None

    baseline_safety = _evaluate_rows(rows)
    baseline_holes = _features_for_rows(rows)[1]
    candidates = []
    max_steps = None if max_horizontal_steps is None else max(0, int(max_horizontal_steps))
    for target_x in range(WIDTH - width + 1):
        if max_steps is not None and abs(target_x - start_x) > max_steps:
            continue
        route_y = _simulate_horizontal_route(
            rows, shape_rows, start_x, start_y, target_x,
            gravity_rate=gravity_rate,
            step_seconds=horizontal_step_seconds,
        )
        if route_y is None:
            continue

        outcome = _drop_lock_rows(rows, piece, target_x, rotation, start_y=route_y)
        if outcome is None:
            continue
        new_rows, cleared, distance = outcome
        gain = score_for_placement(cleared, distance)
        features = _features_for_rows(new_rows)
        safety_delta = _evaluate_rows(new_rows) - baseline_safety
        candidates.append((rotation, target_x, new_rows, cleared, distance,
                           gain, safety_delta, features[1]))

    if not candidates:
        return None
    if any(candidate[7] <= baseline_holes for candidate in candidates):
        candidates = [candidate for candidate in candidates if candidate[7] <= baseline_holes]
    candidates = _filter_next_spawn_candidates(candidates, next_piece, next_spawn_y)
    if next_piece is not None and len(candidates) > LOOKAHEAD_CANDIDATE_LIMIT:
        candidates.sort(
            key=lambda candidate: candidate[5] + BOARD_QUALITY_WEIGHT * candidate[6],
            reverse=True,
        )
        candidates = candidates[:LOOKAHEAD_CANDIDATE_LIMIT]

    best = None
    best_value = float("-inf")
    for rot, x, new_rows, cleared, distance, gain, safety_delta, _holes in candidates:
        value = float(gain) + BOARD_QUALITY_WEIGHT * safety_delta
        if next_piece is not None:
            value += NEXT_PIECE_LOOKAHEAD_WEIGHT * _best_future_value(new_rows, next_piece)
        if value > best_value:
            best_value = value
            best = Move(rot, x, value, cleared, distance, gain)
    return best


class SevenBag:
    """Standard seven-bag piece generator."""

    def __init__(self, seed: int | None = None):
        self._random = random.Random(seed)
        self._bag: list[str] = []

    def next(self) -> str:
        if not self._bag:
            self._bag = list(PIECE_NAMES)
            self._random.shuffle(self._bag)
        return self._bag.pop()


class TetrisGame:
    def __init__(self, seed: int | None = None):
        self.seed = seed
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        self.board = empty_board()
        self.bag = SevenBag(self.seed)
        self.current_piece = self.bag.next()
        self.next_piece = self.bag.next()
        self.lines = 0
        self.score = 0
        self.hard_drop_points = 0
        self.line_clear_points = 0
        self.pieces = 0
        self.game_over = False

    def step(self, move: Move) -> bool:
        """Apply one placement. Return True if the game remains alive."""
        if self.game_over:
            return False
        outcome = drop_and_lock(self.board, self.current_piece, move.x, move.rotation)
        if outcome is None:
            self.game_over = True
            return False
        self.board, cleared, distance = outcome
        self.lines += cleared
        line_points = LINE_CLEAR_POINTS[min(cleared, 4)]
        hard_drop_points = HARD_DROP_POINTS_PER_CELL * distance
        self.line_clear_points += line_points
        self.hard_drop_points += hard_drop_points
        self.score += line_points + hard_drop_points
        self.pieces += 1
        self.current_piece = self.next_piece
        self.next_piece = self.bag.next()
        # A top-out can occur on the next placement; check it in the next step.
        return True

    def render(self) -> str:
        rows = ["+----------+"]
        rows.extend("|" + "".join("##" if cell else "  " for cell in row) + "|" for row in self.board)
        rows.append("+----------+")
        rows.append(
            f"piece={self.current_piece} next={self.next_piece} "
            f"score={self.score} (drop={self.hard_drop_points}, lines={self.line_clear_points}) "
            f"lines={self.lines} pieces={self.pieces}"
        )
        return "\n".join(rows)
