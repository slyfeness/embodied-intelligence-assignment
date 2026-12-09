"""Regression tests for the frozen analysis and the native sampling interface."""
import copy
import unittest
from pathlib import Path

import numpy as np

from eval.metrics import first_stable_window, summarize
from go1study.capability_sampler import no_force_plan, speed_plan, validate_pairing
from go1study.learnability import ChallengeCourse
from go1study.project import ROOT, config
from tools.v7_capability import check_pairs, matched, read_json
from tools.v7_progress import probabilities, split


class V7Tests(unittest.TestCase):
    def test_case_matching_rejects_seed_and_duplicate_corruption(self):
        path=ROOT/"repo/v6/configs/v6_formal_manifest.json"
        cases=read_json(path)["flat"]["cases"]
        index,pairs=check_pairs(list(reversed(cases)))
        self.assertEqual((len(index),len(pairs)),(360,60))
        for field in ("noise_seed","reset_seed","dynamics_seed","start_step","duration"):
            bad=copy.deepcopy(cases)
            bad[0][field]+=1
            with self.assertRaises(AssertionError):
                check_pairs(bad)
        with self.assertRaises(AssertionError):
            check_pairs(cases+[cases[0]])

    def test_virtual_actual_window_and_all_failures_preserved(self):
        settings=config()
        start=30
        duration=.16
        examples=[dict(episode=i,pair_id="test",command=[.8,0,0],speed_bin=1,start_step=start,duration=duration,a=a)
                  for i,a in enumerate((0,3,3))]
        raw=np.zeros((200,3,13))
        end=start+round(duration/.02)+1
        raw[:,:,3]=0
        raw[end:end+25,:,3]=.8
        raw[start+1:start+6,1:,9]=4
        raw[start-1,2,12]=1
        rows,_=summarize(raw,examples,settings,"S2",.02,nonfinite_as_failure=True)
        self.assertEqual(len(rows),3)
        self.assertTrue(rows[0]["virtual_stable"])
        self.assertTrue(rows[1]["recovered_and_survived"])
        self.assertEqual(rows[0]["recovered_tick"],rows[1]["recovered_tick"])
        self.assertTrue(rows[2]["failed_before_push"])
        self.assertFalse(rows[2]["recovered_and_survived"])
        self.assertEqual(first_stable_window([True]*25,0,25,25),24)
        self.assertIsNone(first_stable_window([True]*24,0,25,25))

    def test_all_matched_cells(self):
        for y0 in (False,True):
            for ya in (False,True):
                u=dict(virtual_stable=str(y0),survived="True")
                a=dict(recovered=str(ya),survived="True",recovered_and_survived=str(ya))
                self.assertEqual(matched(u,a),(int(y0),int(ya)))

    def test_split_and_saturation(self):
        u,v=split([dict(pair_id=i) for i in range(64)],"D0_1",300,2,0,7301)
        left,right=[{x["pair_id"] for x in p} for p in (u,v)]
        self.assertEqual((len(left),len(right),len(left&right)),(32,32,0))
        counts=np.full((3,3),64)
        self.assertTrue(np.allclose(probabilities(counts,64,.2)[1],[1/3]*3))
        counts[2,1]-=1
        self.assertAlmostEqual(probabilities(counts,64,.2)[1][1],.8666666666666667)

    def test_shared_t0_and_capability_controls(self):
        count=np.array([[64,60,58],[62,55,52],[47,39,29]])
        static=ChallengeCourse("D1",.2,.2,[0,100])
        adaptive=ChallengeCourse("D2",.2,.2,[0,100])
        self.assertEqual(static.probe(0,count,64)["q"],adaptive.probe(0,count,64)["q"])
        q=static.q.copy()
        static.probe(100,count[::-1,::-1].copy(),64)
        adaptive.probe(100,count[::-1,::-1].copy(),64)
        self.assertEqual(static.q,q)
        self.assertNotEqual(adaptive.q,q)
        base=dict(checkpoint_sha256="model",case_sha256="cases",episode_sha256="episodes",q=q)
        validate_pairing(base,[base.copy(),base.copy()])
        with self.assertRaises(ValueError):
            validate_pairing(base,[base|{"case_sha256":"different"}])
        w=speed_plan([1.,.9,.4])
        self.assertGreater(w[2],w[1])
        np.testing.assert_allclose(speed_plan([1.,1.,1.]),[1/3]*3)
        self.assertAlmostEqual(w@no_force_plan(w,2),.3)
        self.assertAlmostEqual(no_force_plan(w,2)[2],.4)

    def test_rng_and_frozen_budget(self):
        config3=read_json(ROOT/"configs/v4.json")
        self.assertEqual((config3["environments"],config3["steps_per_update"],config3["clip_param"],config3["minibatches"]),
                         (4096,24,.2,4))
        historical=read_json(ROOT/"configs/v6.json")
        self.assertNotIn(716002,historical["evaluation_seeds"].values())
        self.assertNotIn(716003,historical["evaluation_seeds"].values())
        self.assertNotEqual(716002,historical["probe_seed"])


if __name__=="__main__":
    unittest.main(verbosity=2)
