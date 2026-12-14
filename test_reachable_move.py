import unittest

from tetris_core import (
    empty_board,
    best_reachable_move,
    drop_and_lock,
    ROTATIONS,
)


class ReachableMoveTests(unittest.TestCase):
    def test_vertical_i_does_not_try_to_slide_through_blocked_column(self):
        board = empty_board()
        # A block at (8, 0) blocks a vertical I while it is being moved from
        # x=5 to x=9 at y=-2. The final x=9 drop itself is still legal because
        # its vertical column is clear; the route to get there is not.
        board[0][8] = 1
        direct = drop_and_lock(board, "I", 9, 1, start_y=-2)
        self.assertIsNotNone(direct)

        move = best_reachable_move(
            board, "I", None, start_x=5, start_y=-2, rotation=1
        )
        self.assertIsNotNone(move)
        self.assertNotEqual(move.x, 9)
        self.assertLess(move.x, 8)

    def test_current_position_is_a_candidate_when_path_is_blocked(self):
        board = empty_board()
        board[0][6] = 1
        move = best_reachable_move(
            board, "I", None, start_x=5, start_y=-2, rotation=1
        )
        self.assertIsNotNone(move)
        self.assertLessEqual(move.x, 5)

    def test_returns_move_in_observed_rotation(self):
        board = empty_board()
        move = best_reachable_move(
            board, "I", None, start_x=5, start_y=-2, rotation=1
        )
        self.assertIsNotNone(move)
        self.assertEqual(move.rotation, 1)


if __name__ == "__main__":
    unittest.main()
