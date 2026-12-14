import json
import tempfile
import unittest
from pathlib import Path

import tetris_core
from score_model import AdaptiveScoreModel


class AdaptiveScoreModelTests(unittest.TestCase):
    def test_learns_drop_rate_and_line_bonus(self):
        old_drop = tetris_core.HARD_DROP_POINTS_PER_CELL
        old_lines = tetris_core.LINE_CLEAR_POINTS
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "score_model.json"
                model = AdaptiveScoreModel(path)
                self.assertIn("hard drop", model.observe(10, 0, 30))
                self.assertAlmostEqual(tetris_core.HARD_DROP_POINTS_PER_CELL, 3.0)
                self.assertIn("hard drop", model.observe(10, 0, 20))
                self.assertAlmostEqual(tetris_core.HARD_DROP_POINTS_PER_CELL, 2.5)
                self.assertIn("бонус", model.observe(10, 1, 125))
                self.assertAlmostEqual(tetris_core.LINE_CLEAR_POINTS[1], 100.0)
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(saved["drop_samples"], 2)
                self.assertEqual(saved["line_samples"][1], 1)
        finally:
            tetris_core.HARD_DROP_POINTS_PER_CELL = old_drop
            tetris_core.LINE_CLEAR_POINTS = old_lines


if __name__ == "__main__":
    unittest.main()
