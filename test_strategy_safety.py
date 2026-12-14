import unittest

from tetris_core import (
    board_features,
    best_move,
    drop_and_lock,
    empty_board,
    evaluate_board,
    _placement_candidates,
)


class StrategySafetyTests(unittest.TestCase):
    def test_holes_are_penalized_materially(self):
        safe = empty_board()
        unsafe = empty_board()
        unsafe[18][4] = 1
        safe_value = evaluate_board(safe)
        unsafe_value = evaluate_board(unsafe)
        self.assertLess(unsafe_value, safe_value - 40)
        self.assertEqual(board_features(unsafe)["holes"], 1.0)

    def test_planner_prefers_no_new_holes_when_safe_placement_exists(self):
        rows = [
            "..........", "..........", "..........", "..........", "..........",
            "..........", "..........", "..........", "..........", "..........",
            "..........", "..........", "..........", "..........", ".....#....",
            "...#.#....", ".###.#.#..", ".##..#.#..", ".#####.#..", "#.#.#####.",
        ]
        board = [[1 if cell == "#" else 0 for cell in row] for row in rows]
        baseline_holes = board_features(board)["holes"]
        candidates = list(_placement_candidates(board, "J"))
        self.assertTrue(any(board_features(candidate[2])["holes"] <= baseline_holes
                            for candidate in candidates))
        self.assertTrue(any(board_features(candidate[2])["holes"] > baseline_holes
                            for candidate in candidates))

        move = best_move(board, "J", next_piece=None)
        self.assertIsNotNone(move)
        outcome = drop_and_lock(board, "J", move.x, move.rotation)
        self.assertIsNotNone(outcome)
        after_holes = board_features(outcome[0])["holes"]
        self.assertLessEqual(after_holes, baseline_holes)

    def test_features_include_buried_hole_depth_and_transitions(self):
        board = empty_board()
        board[16][4] = 1
        board[17][4] = 1
        features = board_features(board)
        self.assertEqual(features["holes"], 2.0)
        self.assertGreater(features["hole_depth"], 0.0)
        self.assertGreater(features["row_transitions"], 0.0)
        self.assertGreater(features["column_transitions"], 0.0)


if __name__ == "__main__":
    unittest.main()
