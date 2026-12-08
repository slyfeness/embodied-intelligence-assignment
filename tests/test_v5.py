import unittest

import numpy as np


class CalibrationProtocol(unittest.TestCase):
    def test_fixed_and_frontier_preserve_paired_uniform_draw(self):
        from tools.v5_protocol import amplitudes
        draws=np.array([0., .25, .75, 1.])
        np.testing.assert_allclose(amplitudes("fixed",5.,draws,.8),[5.]*4)
        np.testing.assert_allclose(amplitudes("frontier",5.,draws,.8),[4.,4.25,4.75,5.])

    def test_tiny_float_split_never_counts_as_one_course_step(self):
        from tools.v5_protocol import split_updates
        caps=[[3,3,3],[3,3,3+1e-7],[3,3,3.3-1e-7],[3,3.3,3.6]]
        self.assertEqual(split_updates(caps,.3),[False,False,True,True])

    def test_planned_failure_and_early_recovery_never_inflate_success(self):
        from tools.v5_protocol import outcome
        self.assertEqual(outcome(49,1000,True,False,True,False,150),(False,True,False))
        self.assertEqual(outcome(211,1000,True,False,True,True,150),(False,False,False))
        self.assertEqual(outcome(1000,1000,False,True,True,True,150),(True,False,True))

    def test_stratification_keeps_frozen_native_order(self):
        from tools.v5_protocol import indices_by_band
        self.assertEqual(indices_by_band([1,2,1,0,2,0,0,1,2],2).tolist(),[3,5,0,2,1,4])
        with self.assertRaises(ValueError):
            indices_by_band([0,1,1,2],2)
