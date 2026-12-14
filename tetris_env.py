"""Gymnasium environment for optional reinforcement-learning experiments."""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from tetris_core import (HEIGHT, WIDTH, PIECE_NAMES, TetrisGame, ROTATIONS,
                         drop_and_lock, board_features, evaluate_board, LINE_CLEAR_POINTS,
                         HARD_DROP_POINTS_PER_CELL)


class TetrisPlacementEnv(gym.Env):
    """One action = choose rotation and column; the piece is hard-dropped."""

    metadata = {"render_modes": []}

    def __init__(self, max_pieces: int = 250):
        super().__init__()
        self.max_pieces = max_pieces
        # 4 rotations x 10 columns. Actions are clamped to the rightmost legal column.
        self.action_space = spaces.Discrete(4 * WIDTH)
        # Board cells + one-hot current piece + one-hot next piece.
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(HEIGHT * WIDTH + 14,), dtype=np.float32
        )
        self.game = TetrisGame()

    def _observation(self) -> np.ndarray:
        board = np.asarray(self.game.board, dtype=np.float32).reshape(-1)
        current = np.zeros(7, dtype=np.float32)
        nxt = np.zeros(7, dtype=np.float32)
        current[PIECE_NAMES.index(self.game.current_piece)] = 1.0
        nxt[PIECE_NAMES.index(self.game.next_piece)] = 1.0
        return np.concatenate((board, current, nxt)).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        actual_seed = int(self.np_random.integers(0, 2**31 - 1)) if seed is None else seed
        self.game = TetrisGame(seed=actual_seed)
        self.steps = 0
        return self._observation(), {"pieces": 0, "lines": 0}

    def step(self, action: int):
        action = int(action)
        rotation = action // WIDTH
        requested_x = action % WIDTH
        before_board = [row[:] for row in self.game.board]
        outcome = drop_and_lock(self.game.board, self.game.current_piece, requested_x, rotation)
        self.steps += 1

        if outcome is None:
            reward = -10.0
            terminated = True
            truncated = False
            return self._observation(), reward, terminated, truncated, {
                "pieces": self.game.pieces, "lines": self.game.lines, "score": self.game.score,
                "top_out": True
            }

        new_board, cleared, drop_distance = outcome
        self.game.board = new_board
        self.game.lines += cleared
        line_points = LINE_CLEAR_POINTS[min(cleared, 4)]
        hard_drop_points = HARD_DROP_POINTS_PER_CELL * drop_distance
        self.game.line_clear_points += line_points
        self.game.hard_drop_points += hard_drop_points
        self.game.score += line_points + hard_drop_points
        self.game.pieces += 1
        self.game.current_piece = self.game.next_piece
        self.game.next_piece = self.game.bag.next()

        after = board_features(self.game.board)
        before_potential = evaluate_board(before_board)
        after_potential = evaluate_board(self.game.board)
        # Match the online planner's strengthened survival shaping while retaining
        # the in-game score as the main reward signal.
        score_gain = line_points + hard_drop_points
        reward = score_gain / 100.0 + (after_potential - before_potential) / 100.0
        terminated = False
        truncated = self.steps >= self.max_pieces
        return self._observation(), float(reward), terminated, truncated, {
            "pieces": self.game.pieces, "lines": self.game.lines, "cleared": cleared,
            "aggregate_height": after["aggregate_height"], "holes": after["holes"],
            "score": self.game.score, "score_gain": score_gain,
            "hard_drop_distance": drop_distance,
            "hard_drop_points": hard_drop_points, "line_points": line_points
        }
