import unittest
import numpy as np

from vision import ActivePiece, detect_active_piece
from tetris_core import HEIGHT, WIDTH, ROTATIONS


class HighGravityTrackingTests(unittest.TestCase):
    RGB = (220, 70, 50)

    def _frame_cells(self, piece: str, rotation: int, x0: int, y0: int):
        occupied = np.zeros((HEIGHT, WIDTH), dtype=bool)
        colors = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        for dx, dy in ROTATIONS[piece][rotation]:
            x, y = x0 + dx, y0 + dy
            if 0 <= x < WIDTH and 0 <= y < HEIGHT:
                occupied[y, x] = True
                colors[y, x] = self.RGB
        return occupied, colors

    def test_tracks_piece_after_large_downward_gravity_drift_and_horizontal_shift(self):
        # The I was rotated near the ceiling, then moved right while fast gravity
        # advanced it several rows before the next WGC screenshot.
        occupied, colors = self._frame_cells("I", 1, 8, 7)
        reference = ActivePiece(
            name="I", rotation=1, x=5, y=-1,
            cells=((5, 0), (5, 1), (5, 2)), rgb=self.RGB
        )
        active, message = detect_active_piece(
            occupied, colors, reference=reference, expected_x=8
        )
        self.assertIsNotNone(active, message)
        self.assertEqual(active.name, "I")
        self.assertEqual(active.rotation, 1)
        self.assertEqual(active.x, 8)
        self.assertEqual(active.y, 7)
        self.assertIn("drift_y=+8.0", message)

    def test_tracks_top_clipped_piece_after_large_horizontal_shift(self):
        occupied, colors = self._frame_cells("I", 1, 8, -1)
        reference = ActivePiece(
            name="I", rotation=1, x=5, y=-1,
            cells=((5, 0), (5, 1), (5, 2)), rgb=self.RGB
        )
        active, message = detect_active_piece(
            occupied, colors, reference=reference, expected_x=8
        )
        self.assertIsNotNone(active, message)
        self.assertEqual(active.x, 8)
        self.assertEqual(active.y, -1)
        self.assertIn("visible=3/4", message)

    def test_rejects_unrelated_piece_type(self):
        occupied, colors = self._frame_cells("T", 0, 7, 7)
        reference = ActivePiece(
            name="I", rotation=1, x=5, y=-1,
            cells=((5, 0), (5, 1), (5, 2)), rgb=self.RGB
        )
        active, _ = detect_active_piece(
            occupied, colors, reference=reference, expected_x=8
        )
        self.assertIsNone(active)


if __name__ == "__main__":
    unittest.main()
