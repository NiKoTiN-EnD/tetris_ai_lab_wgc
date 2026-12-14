"""Regression tests for rotation while a piece is clipped above board row 0."""
import unittest
import numpy as np

from vision import ActivePiece, detect_active_piece
from tetris_core import ROTATIONS


class PartialTopSpawnVisionTest(unittest.TestCase):
    def test_tracks_three_visible_cells_after_top_clipped_rotation(self):
        width, height = 10, 20
        occupied = np.zeros((height, width), dtype=bool)
        colors = np.zeros((height, width, 3), dtype=np.uint8)
        piece_color = (220, 45, 35)

        # Before W: full T in rotation 0 at (4, 0).
        old_shape = ROTATIONS["T"][0]
        old_cells = tuple(sorted(((4 + dx, 0 + dy) for dx, dy in old_shape),
                                  key=lambda p: (p[1], p[0])))
        reference = ActivePiece("T", 0, 4, 0, old_cells, piece_color)

        # After W: rotation 1 with logical y=-1. One of four cells is above
        # the visible board; three remain visible and form an exact subset.
        new_shape = ROTATIONS["T"][1]
        visible_cells = [(4 + dx, -1 + dy) for dx, dy in new_shape
                         if 0 <= -1 + dy < height]
        self.assertEqual(len(visible_cells), 3)
        for x, y in visible_cells:
            occupied[y, x] = True
            colors[y, x] = piece_color

        active, message = detect_active_piece(occupied, colors, reference=reference)
        self.assertIsNotNone(active, message)
        self.assertEqual(active.name, "T")
        self.assertEqual(active.rotation, 1)
        self.assertEqual(active.x, 4)
        self.assertEqual(active.y, -1)
        self.assertEqual(set(active.cells), set(visible_cells))
        self.assertIn("visible=3/4", message)

    def test_does_not_guess_from_only_one_visible_cell(self):
        occupied = np.zeros((20, 10), dtype=bool)
        colors = np.zeros((20, 10, 3), dtype=np.uint8)
        piece_color = (220, 45, 35)
        old_shape = ROTATIONS["T"][0]
        old_cells = tuple(sorted(((4 + dx, dy) for dx, dy in old_shape),
                                 key=lambda p: (p[1], p[0])))
        reference = ActivePiece("T", 0, 4, 0, old_cells, piece_color)
        occupied[0, 4] = True
        colors[0, 4] = piece_color

        active, message = detect_active_piece(occupied, colors, reference=reference)
        self.assertIsNone(active)
        self.assertIn("2-3 видимые клетки", message)


if __name__ == "__main__":
    unittest.main()
