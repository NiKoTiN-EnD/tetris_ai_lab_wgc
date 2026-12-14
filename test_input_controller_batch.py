import unittest

from input_controller import WindowMessageInputController


class FakeUser32:
    def __init__(self):
        self.events = []

    def IsWindow(self, hwnd):
        return 1

    def IsIconic(self, hwnd):
        return 0

    def MapVirtualKeyW(self, vk, mode):
        return vk

    def PostMessageW(self, hwnd, message, vk, lparam):
        self.events.append((message, vk))
        return 1


class BatchInputTests(unittest.TestCase):
    def make_controller(self):
        controller = object.__new__(WindowMessageInputController)
        controller.hwnd = 123
        controller.user32 = FakeUser32()
        controller.move_hold_seconds = 0.0
        controller.move_gap_seconds = 0.0
        return controller

    def test_horizontal_move_posts_down_up_for_each_cell(self):
        controller = self.make_controller()
        controller.move_horizontal(3)
        self.assertEqual(controller.user32.events, [
            (0x0100, 0x44), (0x0101, 0x44),
            (0x0100, 0x44), (0x0101, 0x44),
            (0x0100, 0x44), (0x0101, 0x44),
        ])

    def test_negative_horizontal_move_uses_a(self):
        controller = self.make_controller()
        controller.move_horizontal(-2)
        self.assertEqual(controller.user32.events, [
            (0x0100, 0x41), (0x0101, 0x41),
            (0x0100, 0x41), (0x0101, 0x41),
        ])

    def test_zero_move_sends_no_messages(self):
        controller = self.make_controller()
        controller.move_horizontal(0)
        self.assertEqual(controller.user32.events, [])


if __name__ == "__main__":
    unittest.main()
