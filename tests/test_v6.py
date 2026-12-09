import unittest

import numpy as np

from go1study.learnability import ChallengeCourse, sampling_plan, score, wilson


class LearnabilityTests(unittest.TestCase):
    def test_bernoulli_score_and_exploration(self):
        np.testing.assert_allclose(score([[0, .5, 1]]*3), [[0,1,0]]*3)
        report=sampling_plan([[0,32,64]]*3,64,.2)
        np.testing.assert_allclose(report["q"],[1/15,13/15,1/15])
        np.testing.assert_allclose(sampling_plan([[0,64,0]]*3,64,.2)["q"],np.full(3,1/3))

    def test_scores_are_computed_before_averaging_three_bands(self):
        report=sampling_plan([[0,32,0],[64,32,64],[0,32,0]],64,.2)
        np.testing.assert_allclose(report["q"],[1/15,13/15,1/15])

    def test_four_policy_modes_distinguish_start_and_later_updates(self):
        for mode in ("B0","B1","D0","D1","D2"):
            c=ChallengeCourse(mode,.2,.2,[0,100])
            a=c.probe(0,[[0,32,0]]*3,64)
            b=c.probe(100,[[32,0,0]]*3,64)
            expected=(a["applied_q"]!=b["applied_q"])
            self.assertEqual(expected,mode=="D2")
            if mode=="D0":
                np.testing.assert_allclose(b["applied_q"],np.full(3,1/3))
            with self.assertRaises(ValueError):
                c.probe(101,[[32,0,0]]*3,64)

    def test_probe_global_course_preserves_initial_cap(self):
        c=ChallengeCourse("B1-P",.2,.2,[0,100])
        self.assertEqual(c.probe(0,[[192]]*3,192)["applied_cap"],3.)
        self.assertEqual(c.probe(100,[[192]]*3,192)["applied_cap"],3.3)

    def test_wilson_and_invalid_denominator(self):
        lo,hi=wilson(0,64)
        self.assertAlmostEqual(lo,0.)
        self.assertAlmostEqual(hi,.05662406097,places=6)
        with self.assertRaises(ValueError):
            sampling_plan([[0,65,0]]*3,64,.2)


if __name__ == "__main__":
    unittest.main()
