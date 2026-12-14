"""Offline regression test against the user's supplied Cristalix screenshot."""
from pathlib import Path
import unittest

import cv2

from vision import ROI, observe_frame


class SampleVisionTest(unittest.TestCase):
    def test_user_sample_detects_active_z_and_next_s(self):
        path = Path(__file__).parent / "test_data" / "cristalix_sample.webp"
        if not path.exists():
            self.skipTest("sample image fixture not included")
        frame = cv2.imread(str(path))
        self.assertIsNotNone(frame)
        obs = observe_frame(frame, ROI(20, 62, 318, 640), ROI(355, 58, 187, 150))
        self.assertIsNotNone(obs.active, obs.debug_message)
        self.assertEqual(obs.active.name, "Z")
        self.assertEqual(obs.active.rotation, 0)
        self.assertEqual(obs.active.x, 4)
        self.assertEqual(obs.next_piece, "S")
        tracked = observe_frame(frame, ROI(20, 62, 318, 640), ROI(355, 58, 187, 150),
                                reference=obs.active)
        self.assertEqual(tracked.active.cells, obs.active.cells)
        self.assertIsNotNone(obs.locked_board)
        self.assertEqual(sum(sum(row) for row in obs.locked_board), int(obs.occupied.sum()) - 4)


if __name__ == "__main__":
    unittest.main()
