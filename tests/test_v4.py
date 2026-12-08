import unittest

from tools.v4_protocol import auc, dev_verdict, optimizer_receipt, force_receipt


class TestV4(unittest.TestCase):
    def test_auc_uses_fixed_positive_support(self):
        self.assertAlmostEqual(auc({0: 1, 3: 1, 4.5: 0.5, 6: 0}, (3, 4.5, 6)), 0.5)
        with self.assertRaises(KeyError):
            auc({3: 1, 6: 0}, (3, 4.5, 6))

    def test_development_gate_checks_motion_and_auc(self):
        good = [{"motion_pass": True, "recovery_auc": .9} for _ in range(4)]
        self.assertTrue(dev_verdict(good, 0.05, learns=True, numerical=True)["passed"])
        good[1]["motion_pass"] = good[2]["motion_pass"] = False
        self.assertFalse(dev_verdict(good, 0.05, learns=True, numerical=True)["passed"])
        good[1]["motion_pass"] = good[2]["motion_pass"] = True
        good[-1]["recovery_auc"] = .83
        self.assertFalse(dev_verdict(good, 0.05, learns=True, numerical=True)["passed"])
        self.assertFalse(dev_verdict(good, 0.05, learns=False, numerical=True)["passed"])

    def test_lr_cannot_misstate_update(self):
        self.assertEqual(optimizer_receipt(.00003, [.00003], .00003), [.00003])
        with self.assertRaises(ValueError):
            optimizer_receipt(.00003, [.0003], .00003)

    def test_no_push_asserts_physical_force(self):
        self.assertEqual(force_receipt(False, 0, 0), {"active_samples": 0, "max_abs_force_N": 0})
        with self.assertRaises(ValueError):
            force_receipt(False, 1, .2)


class TestV4CourseRegression(unittest.TestCase):
    def test_B0_B1_B2_distinction_and_version(self):
        from go1study.scheduler import CapScheduler
        params={"cadence":25,"maximum":3.0,"minimum":.3,"initial":.6,"increment":.3,
                "min_episodes":32,"frontier_fraction":.8,"raise_threshold":.8,"lower_threshold":.6}
        fixed=CapScheduler(params,"fixed")
        self.assertEqual(fixed.caps.tolist(),[3.0]*3)
        global_course=CapScheduler(params,"global")
        bands=CapScheduler(params,"speed")
        for course in (fixed,global_course,bands):
            for band in range(3):
                for _ in range(32):
                    self.assertTrue(course.register(band,band==0,planned=True,version=0,
                                                    amplitude=float(course.caps[band]),episode_cap=float(course.caps[band])))
            self.assertIsNone(course.maybe_update(24))
            decision=course.maybe_update(25)
            if course is not fixed:
                self.assertEqual(decision.current_version,1)
                self.assertFalse(course.register(0,True,planned=True,version=0,amplitude=1,episode_cap=1))
        self.assertEqual(len(set(global_course.caps)),1)
        self.assertGreater(bands.caps[0],bands.caps[1])
        self.assertEqual(fixed.caps.tolist(),[3.0]*3)

    def test_early_failure_stays_in_primary_denominator(self):
        import numpy as np
        from eval.metrics import summarize
        from go1study.project import config
        rows=np.zeros((40,1,13))
        rows[4,0,12]=1
        cases=[{"episode":0,"pair_id":"test","speed_bin":0,"command":[.4,0],"a":3.0,
                "direction":[0,1,0],"start_step":12,"duration":.16}]
        result,_=summarize(rows,cases,config(),"S2",.02)
        self.assertTrue(result[0]["scheduled_push"] and result[0]["failed_before_push"])
        self.assertFalse(result[0]["recovered_and_survived"])
