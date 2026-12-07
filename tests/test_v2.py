import unittest

import numpy as np

from eval.metrics import summarize
from go1study.project import config
from go1study.scheduler import CapScheduler


class EvaluationMetrics(unittest.TestCase):
    def scenario(self, a, err=0.0, fail=None):
        data = np.zeros((1000,1,13),dtype=np.float32)
        data[:,0,3] = 0.8 + err
        if a:
            data[251:258,0,10] = 10.0
        if fail is not None:
            data[fail,0,12] = 1
        case = dict(episode=0, pair_id="P00", speed_bin=1, command=[.8,0,0], start_step=250, duration=.16,a=a)
        return summarize(data,[case],config(),"S2",.02)[0][0]

    def test_standing_survives_but_fails_tracking(self):
        row=self.scenario(0,-.8)
        self.assertTrue(row.get("survived"))
        self.assertFalse(row["task_success"])
        self.assertIsNone(row["recovered"])
        self.assertFalse(row["virtual_stable"])

    def test_scheduled_fall_before_push_counts_as_recovery_failure(self):
        row=self.scenario(3,fail=99)
        self.assertTrue(row["failed_before_push"])
        self.assertTrue(row["scheduled_push"])
        self.assertFalse(row["recovered"])
        self.assertFalse(row["recovered_and_survived"])
        self.assertFalse(row["pre_push_stable"])

    def test_recovery_can_precede_later_fall(self):
        row=self.scenario(1.5,fail=600)
        self.assertTrue(row["pre_push_stable"])
        self.assertTrue(row["recovered"])
        self.assertFalse(row["recovered_and_survived"])
        self.assertFalse(row["task_success"])
        self.assertAlmostEqual(row["impulse_y_ns"],1.4,places=6)

    def test_zero_is_virtual_only(self):
        row=self.scenario(0)
        self.assertTrue(row["task_success"])
        self.assertTrue(row["virtual_stable"])
        self.assertIsNone(row["recovered"])
        self.assertFalse(row["scheduled_push"])


class CourseFeedback(unittest.TestCase):
    def scheduler(self,mode):
        p=dict(config()["course"],min_episodes=2,frontier_fraction=.8)
        return CapScheduler(p,mode)

    def register(self,s,slot,success,*,planned=True,version=None,ratio=.9):
        s.register(slot, success, planned=planned, version=s.version if version is None else version,
                   amplitude=s.caps[slot]*ratio, episode_cap=s.caps[slot])

    def test_same_three_band_gate_and_divergence(self):
        for mode in ("fixed","global","speed"):
            s=self.scheduler(mode)
            baseline=s.caps.copy()
            for b in (0,1):
                for _ in range(2):
                    self.register(s,b,b==0)
            s.maybe_update(25)
            np.testing.assert_allclose(s.caps,baseline)
            for _ in range(2):
                self.register(s,2,False)
            s.maybe_update(50)
            np.testing.assert_allclose(s.caps, {"fixed":[3,3,3],"global":[.3,.3,.3],"speed":[.9,.3,.3]}[mode])

    def test_early_failure_counted_unplanned_and_easy_ignored(self):
        s=self.scheduler("speed")
        self.register(s,0,False)
        self.register(s,0,True,planned=False)
        self.register(s,0,True,ratio=.2)
        self.assertEqual(s.counts.tolist(),[1,0,0])
        self.assertEqual(s.successes.tolist(),[0,0,0])

    def test_outdated_episode_does_not_contaminate_new_batch(self):
        s=self.scheduler("speed")
        for b in range(3):
            for _ in range(2):
                self.register(s,b,True)
        s.maybe_update(25)
        self.assertEqual(s.version,1)
        self.register(s,0,False,version=0)
        self.assertEqual(s.counts.tolist(),[0,0,0])


if __name__=="__main__":
    unittest.main()
