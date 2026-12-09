"""Keep the evaluation denominator and post-push window tied to the protocol."""
import unittest

import numpy as np

from eval.run import FEATURES, summarize, valid_window


class FrozenMetricTest(unittest.TestCase):
    def setUp(self):
        self.case = {"seed": 15, "vx": .8, "yaw": .2, "cell": [4, 3]}
        self.options = dict(failure_error=[3.0, 2.4], joint_rmse_thresholds=[.3, .35],
                            push_start=250, push_ticks=8, recovery_steps=100,
                            recovery_contiguous_steps=25, recovery_speed_tol=.2,
                            recovery_attitude_limit_deg=15.0)
        self.packet = np.zeros((1000, 1, len(FEATURES)))
        self.packet[:, 0, 0] = .8
        self.packet[:, 0, 2] = .2

    def test_fall_costs_the_rest_of_the_fixed_horizon(self):
        self.packet[249, 0, 6] = 1
        row, = summarize(self.packet, [self.case], "main", self.options)
        self.assertEqual(row["stop"], "FALL")
        self.assertEqual(row["steps"], 250)
        self.assertAlmostEqual(row["rmse_v"], 3 * np.sqrt(.75))
        self.assertAlmostEqual(row["rmse_yaw"], 2.4 * np.sqrt(.75))
        self.assertFalse(row["success"])

    def test_nan_at_first_step_remains_in_the_denominator(self):
        self.packet[0, 0, 0] = np.nan
        row, = summarize(self.packet, [self.case], "main", self.options)
        self.assertEqual(row["steps"], 0)
        self.assertEqual(row["rmse_v"], 3)
        self.assertEqual(row["stop"], "NUMERICAL")

    def test_recovery_requires_window_before_deadline(self):
        self.packet[258:334, 0, 0] = .1
        row, = summarize(self.packet, [self.case], "push", self.options)
        self.assertFalse(row["window"])
        self.packet[333, 0, 0] = .8
        row, = summarize(self.packet, [self.case], "push", self.options)
        self.assertTrue(row["window"])
        self.assertTrue(row["recovery_survived"])
        self.assertFalse(valid_window([True] * 24 + [False] + [True] * 24, 25))


if __name__ == "__main__":
    unittest.main()
