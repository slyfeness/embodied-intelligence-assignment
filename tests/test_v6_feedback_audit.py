import unittest

from tools.v6_feedback_audit import Decision, Episode, tally, next_caps, right_censor


class AuditBehavior(unittest.TestCase):
    def setUp(self):
        self.decision = Decision(25, 0, (3, 3, 3), (3, 3, 3))

    def test_only_matching_frontier_started_at_decision_is_cohort(self):
        inputs = [
            Episode(1, 0, 40, 0, 0, 0, 2.5, 3, True, False, True),
            Episode(2, 600, 1600, 0, 1, 0, 2.7, 3, True, True, False),
            Episode(3, 601, 1601, 1, 1, 0, 2.9, 3, True, True, True),
            Episode(4, 0, 30, 0, 0, 0, 2.0, 3, True, False, False),
            Episode(5, 0, 1000, 0, 1, 0, 2.6, 3, False, True, False),
        ]
        self.assertEqual(tally(self.decision, inputs),
                         {"accepted": ([1,0,0],[0,0,0]),"later":([1,0,0],[1,0,0])})

    def test_global_and_independent_thresholds_follow_the_original(self):
        self.assertEqual(next_caps((3.,3.,3.),[.5,.8,1.],"speed"), [2.7,3.3,3.3])
        self.assertEqual(next_caps((3.,3.,3.),[.5,.8,1.],"global"), [3.,3.,3.])
        self.assertEqual(next_caps((6.,6.,6.),[1.,1.,1.],"global"), [6.,6.,6.])

    def test_unlogged_right_censor_has_an_inferred_version_not_an_outcome(self):
        self.assertEqual(right_censor({0:599,1:600,2:601}, [0]*25+[1]*17, 1000),
                         {0:(599,0),1:(600,0),2:(601,1)})


if __name__ == "__main__":
    unittest.main()
