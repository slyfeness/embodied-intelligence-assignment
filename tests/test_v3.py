"""Check V3's independent calculations and fixed-step conventions."""
import unittest

import numpy as np
import torch

from go1study.environment import PACKET_COLUMNS
from go1study.v3_ppo_audit import gae_targets, gaussian_kl, log_prob
from go1study.v3_training import motion_rows


class TestPPOAudit(unittest.TestCase):
    def test_gaussian_raw_log_prob(self):
        raw=torch.tensor([[2.0,-1.25,0.5]])
        mean=torch.tensor([[0.2,0.3,0.4]])
        std=torch.tensor([[0.4,0.6,0.5]])
        self.assertTrue(torch.allclose(log_prob(raw,mean,std),torch.distributions.Normal(mean,std).log_prob(raw).sum(-1)))
        self.assertFalse(torch.equal(log_prob(raw,mean,std),log_prob(raw.clamp(-1,1),mean,std)))

    def test_kl_matches_torch_and_zero_at_identity(self):
        old=torch.distributions.Normal(torch.tensor([0.,.5]),torch.tensor([.3,.7]))
        new=torch.distributions.Normal(torch.tensor([.2,.4]),torch.tensor([.5,.7]))
        actual=gaussian_kl(old.mean,old.stddev,new.mean,new.stddev)
        self.assertTrue(torch.allclose(actual,torch.distributions.kl_divergence(old,new).sum()))
        self.assertEqual(gaussian_kl(old.mean,old.stddev,old.mean,old.stddev).item(),0.)

    def test_gae_separates_episodes_and_uses_timeout_reward(self):
        # At a done row the upstream-injected time-limit value enters solely through reward.
        reward=torch.tensor([[[1.]],[[1.5]],[[2.]]])
        done=torch.tensor([[[False]],[[True]],[[False]]])
        value=torch.tensor([[[.1]],[[.2]],[[.3]]])
        got=gae_targets(reward,done,value,torch.tensor([[4.]]),.5,.5).flatten()
        torch.testing.assert_close(got,torch.tensor([1.425,1.5,4.]))

    def test_motion_only_counts_completed_rows_and_penalizes_early_failure(self):
        at={name:i for i,name in enumerate(PACKET_COLUMNS)}
        rows=np.zeros((2,len(at)+6))
        rows[0,at["episode_step"]]=10
        rows[0,at["tracking_sum"]]=9
        rows[0,-1]=1
        rows[1,at["bin"]]=1
        rows[1,at["episode_step"]]=4
        rows[1,at["failed"]]=1
        rows[1,at["planned"]]=1
        rows[1,at["start"]]=5
        result=motion_rows(rows,10,2.5)
        self.assertEqual([r["completed"] for r in result],[1,1,0])
        self.assertEqual(result[0]["task_success"],1)
        self.assertEqual(result[1]["pre_push_failure"],1)
        self.assertAlmostEqual(result[1]["fixed_horizon_rmse"],np.sqrt(6*6.25/10))


if __name__=="__main__":
    unittest.main()
