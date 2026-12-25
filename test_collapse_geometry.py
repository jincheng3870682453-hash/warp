import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from warp import predictive_infonce

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'research'))
from jepa_collapse_geometry_audit import (
    NoisyMixedWorld, JEPAPlannerModel, step_env, closed_loop_mpc,
)


class TestPredictiveInfoNCE(unittest.TestCase):
    def test_soft_and_hard_nonneg_and_alignment(self):
        torch.manual_seed(0)
        tgt = torch.randn(64, 4, 4)
        pred_good = (tgt + 0.01 * torch.randn_like(tgt)).requires_grad_(True)
        for soft in (True, False):
            loss_good = predictive_infonce(pred_good, tgt, soft=soft)
            loss_bad = predictive_infonce(tgt[torch.randperm(64)], tgt, soft=soft)
            self.assertTrue(loss_good.item() >= 0.0)
            self.assertLess(loss_good.item(), loss_bad.item())

    def test_gradients_flow_to_pred_not_target(self):
        tgt = torch.randn(16, 4, 4, requires_grad=True)
        pred = torch.randn(16, 4, 4, requires_grad=True)
        loss = predictive_infonce(pred, tgt, soft=True)
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertIsNone(tgt.grad)


class TestNoisyMixedWorldAndMPC(unittest.TestCase):
    def test_signal_shared_and_noise_independent(self):
        w = NoisyMixedWorld(q_seed=991, sigma_n=3.0, d_nuis=24, seed=1)
        s = torch.tensor([[0, 1, 2, 0], [2, 2, 1, 1]])
        x1, x2 = w.obs(s), w.obs(s)
        self.assertTrue(torch.allclose(x1[:, :12], x2[:, :12]))
        self.assertFalse(torch.allclose(x1[:, 12:], x2[:, 12:]))

    def test_step_env_rules(self):
        s = torch.tensor([[0, 0, 0, 0], [2, 2, 1, 2]])
        a = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]])
        out = step_env(s, a)
        # row0: (0+1)%3=1, (0-1)%3=2, (0+1)%3=1, (0+2+1)%3=0
        # row1: (2+1)%3=0, (2-1)%3=1, (2+0)%3=2, (2+2+1)%3=2
        self.assertEqual(out.tolist(), [[1, 2, 1, 0], [0, 1, 2, 2]])

    def test_untrained_mpc_smoke(self):
        w = NoisyMixedWorld(q_seed=991, sigma_n=0.0, seed=0)
        m = JEPAPlannerModel(w.obs_dim, k=4, l=4)
        res = closed_loop_mpc(m, w, 'vic_w0.5', n_ep=8, h_plan=2, max_env_steps=2, n_cand=16)
        self.assertIn('plan_succ', res)
        self.assertTrue(0.0 <= res['plan_succ'] <= 1.0)


if __name__ == '__main__':
    unittest.main()
