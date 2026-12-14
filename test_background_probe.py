import sys
import unittest
import numpy as np

from background_probe import pixel_quality, make_key_lparams


class BackgroundProbeTests(unittest.TestCase):
    def test_black_frame_is_not_useful(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        self.assertFalse(pixel_quality(frame)["useful"])

    def test_nonuniform_frame_may_be_useful(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[20:80, 20:80] = (120, 180, 220)
        self.assertTrue(pixel_quality(frame)["useful"])

    @unittest.skipUnless(sys.platform == "win32", "Win32 only")
    def test_key_lparam(self):
        down, up = make_key_lparams(ord("M"))
        self.assertEqual(down & 0xFFFF, 1)
        self.assertTrue(up & (1 << 31))
        self.assertTrue(up & (1 << 30))


if __name__ == "__main__":
    unittest.main()
