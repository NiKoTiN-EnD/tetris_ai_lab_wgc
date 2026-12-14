import unittest
from unittest.mock import patch

import numpy as np

from vision import ActivePiece
from online_agent import wait_for_stable_active_pose


class StableMovementTrackingTests(unittest.TestCase):
    def make_observation(self, x, board=None):
        if board is None:
            board = np.zeros((20, 10), dtype=np.uint8)
        active = ActivePiece(
            name="L",
            rotation=1,
            x=x,
            y=0,
            cells=((x, 0), (x, 1), (x + 1, 1), (x + 2, 1)),
            rgb=(220, 70, 50),
        )
        return type("Observation", (), {
            "active": active,
            "locked_board": board,
            "debug_message": f"tracked=L rot=1 x={x} y=0",
        })()

    def test_waits_until_two_consecutive_frames_have_same_pose(self):
        frames = [np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(3)]
        observations = [
            self.make_observation(1),  # first frame arrives before queue is drained
            self.make_observation(0),  # late A/D message changes the position
            self.make_observation(0),  # stable position
        ]
        reference = ActivePiece("L", 1, 2, -1, ((2, 0),), (220, 70, 50))
        baseline = np.zeros((20, 10), dtype=np.uint8)

        with patch("online_agent.grab_frame", side_effect=frames), \
             patch("online_agent.get_observation", side_effect=observations) as observe:
            frame, obs, error = wait_for_stable_active_pose(
                object(), {}, reference, "L", baseline, expected_x=1,
                stable_frames=2, max_frames=5,
            )

        self.assertIsNone(error)
        self.assertIsNotNone(frame)
        self.assertEqual(obs.active.x, 0)
        self.assertEqual(observe.call_count, 3)

    def test_fails_closed_when_locked_board_changes(self):
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        changed = np.zeros((20, 10), dtype=np.uint8)
        changed[19, 0] = 1
        observation = self.make_observation(1, board=changed)
        reference = ActivePiece("L", 1, 2, -1, ((2, 0),), (220, 70, 50))
        baseline = np.zeros((20, 10), dtype=np.uint8)

        with patch("online_agent.grab_frame", return_value=frame), \
             patch("online_agent.get_observation", return_value=observation):
            _, _, error = wait_for_stable_active_pose(
                object(), {}, reference, "L", baseline, expected_x=1,
                stable_frames=2, max_frames=5,
            )

        self.assertIsNotNone(error)
        self.assertIn("закреплённое поле изменилось", error)


if __name__ == "__main__":
    unittest.main()
