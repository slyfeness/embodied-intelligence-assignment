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
