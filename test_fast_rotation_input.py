import unittest
from unittest.mock import Mock, call

from input_controller import WindowMessageInputController


class FastRotationInputTests(unittest.TestCase):
    def test_tap_fast_uses_separate_rotation_timing(self):
        controller = WindowMessageInputController.__new__(WindowMessageInputController)
        controller.move_hold_seconds = 0.018
        controller.move_gap_seconds = 0.003
        controller.rotate_hold_seconds = 0.030
        controller.rotate_gap_seconds = 0.005
        controller._tap_with_timing = Mock()
        controller.tap_fast("w")
        controller._tap_with_timing.assert_called_once_with("w", 0.030, 0.005)

    def test_horizontal_move_uses_move_profile(self):
        controller = WindowMessageInputController.__new__(WindowMessageInputController)
        controller.move_hold_seconds = 0.018
        controller.move_gap_seconds = 0.003
        controller._tap_with_timing = Mock()
        controller.move_horizontal(-2)
        controller._tap_with_timing.assert_has_calls([
            call("a", 0.018, 0.003),
            call("a", 0.018, 0.003),
        ])


if __name__ == "__main__":
    unittest.main()
