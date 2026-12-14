import unittest

from tetris_core import (
    BASE_SHAPES, ROTATIONS, TetrisGame, best_move, drop_and_lock, empty_board,
)


class TetrisCoreTests(unittest.TestCase):
    def test_each_piece_has_four_cells_in_each_rotation(self):
        for piece in BASE_SHAPES:
            for shape in ROTATIONS[piece]:
                self.assertEqual(len(shape), 4)
                self.assertEqual(len(set(shape)), 4)

    def test_empty_board_has_a_legal_move_for_every_piece(self):
        board = empty_board()
        for piece in BASE_SHAPES:
            self.assertIsNotNone(best_move(board, piece), piece)

    def test_drop_changes_board_without_mutating_original(self):
        board = empty_board()
        outcome = drop_and_lock(board, "O", 0, 0)
        self.assertIsNotNone(outcome)
        new_board, cleared, distance = outcome
        self.assertEqual(cleared, 0)
        self.assertEqual(distance, 20)
        self.assertEqual(sum(sum(row) for row in board), 0)
        self.assertEqual(sum(sum(row) for row in new_board), 4)

    def test_hard_drop_distance_contributes_to_score(self):
        game = TetrisGame(seed=123)
        # Force an O piece on an empty board: it falls 20 rows in this simulator.
        from tetris_core import score_for_placement
        self.assertEqual(score_for_placement(0, 20), 40)

    def test_one_line_and_hard_drop_score_model(self):
        from tetris_core import score_for_placement
        # Provisional level-1 model: 100 for one line + 2 points x 20 rows.
        self.assertEqual(score_for_placement(1, 20), 140)

    def test_online_hard_drop_distance_starts_from_current_row(self):
        board = empty_board()
        outcome = drop_and_lock(board, "O", 0, 0, start_y=7)
        self.assertIsNotNone(outcome)
        _, cleared, distance = outcome
        self.assertEqual(cleared, 0)
        self.assertEqual(distance, 11)

    def test_seed_is_deterministic(self):
        a, b = TetrisGame(seed=123), TetrisGame(seed=123)
        seq_a, seq_b = [], []
        for _ in range(20):
            seq_a.append(a.current_piece)
            seq_b.append(b.current_piece)
            ma = best_move(a.board, a.current_piece, a.next_piece)
            mb = best_move(b.board, b.current_piece, b.next_piece)
            self.assertIsNotNone(ma)
            self.assertIsNotNone(mb)
            a.step(ma)
            b.step(mb)
        self.assertEqual(seq_a, seq_b)
        self.assertEqual(a.board, b.board)


if __name__ == "__main__":
    unittest.main()
