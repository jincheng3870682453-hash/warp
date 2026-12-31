"""Fast CPU tests for local-action slot wiring and closed-form residual adaptation."""
import unittest

import torch

from research.control.local_causal_slots import LocalSlotPredictor
from research.control.pure_mse_adapt import (
    fast_predict_slot,
    phi_features,
    theta_prior_vec,
)


class TestLocalCausalSlots(unittest.TestCase):
    def test_purifier_zero_init_is_exact_identity(self):
        from research.control.latent_purifier_lab import PerSlotPurifier
        pur = PerSlotPurifier(k=4, l=4, nonlin=True)
        z = torch.randn(32, 4, 4)
        assert torch.equal(pur(z), z)


    def test_local_predictor_near_identity_and_action_isolation(self):
        torch.manual_seed(0)
        k, l = 4, 4
        pred = LocalSlotPredictor(k=k, l=l, local_action=True)
        z = torch.randn(16, k, l)
        a = torch.randint(0, 2, (16, k)).float()
        out0 = pred(z, a)
        # At initialization effects=0, offsets=0, base=I -> exact identity mapping
        assert torch.allclose(out0, z, atol=1e-6)

        with torch.no_grad():
            pred.effects.fill_(0.3)
            pred.offsets.fill_(0.1)
        a2 = a.clone()
        a2[:, 1] = 1.0 - a2[:, 1]
        out_a = pred(z, a)
        out_b = pred(z, a2)
        # Slot 0 output must not depend on slot 1's button under local_action=True
        assert torch.allclose(out_a[:, 0], out_b[:, 0], atol=1e-6)
        assert not torch.allclose(out_a[:, 1], out_b[:, 1], atol=1e-4)


    def test_phi_features_match_bilinear_predictor_and_closed_form(self):
        torch.manual_seed(1)
        k, l = 4, 4
        pred = LocalSlotPredictor(k=k, l=l, local_action=True)
        with torch.no_grad():
            pred.base.copy_(torch.randn(k, l, l) * 0.3 + torch.eye(l))
            pred.effects.copy_(torch.randn(k, 1, l, l) * 0.2)
            pred.offsets.copy_(torch.randn(k, 1, l) * 0.1)
        z = torch.randn(32, k, l)
        a = torch.randint(0, 2, (32, k)).float()

        # 1) Design matrix identity: fast_predict_slot with extracted theta equals forward(z, a)
        ref = pred(z, a)
        for i in range(k):
            th = theta_prior_vec(pred, i)
            got = fast_predict_slot(z[:, i], a[:, i], th)
            assert torch.allclose(got, ref[:, i], atol=1e-5), (got - ref[:, i]).abs().max()

        # 2) Closed-form ridge solve recovers a target linear operator in one shot (no SGD)
        th_target = torch.randn(l, 2 * l + 1)
        phi = phi_features(z[:, 0], a[:, 0])  # (B, l_out, P)
        y = (phi * th_target.unsqueeze(0)).sum(-1)  # (B, l_out)
        # Normal equations per output dimension share same design matrix on features
        # phi[:, m, p] = z or a*z or a independent of m -> use phi[0,0] pattern via explicit construction
        X = torch.cat([z[:, 0], a[:, 0:1] * z[:, 0], a[:, 0:1]], dim=1)  # (B, 2l+1)
        assert torch.allclose(X @ th_target.T, y, atol=1e-5)
        lam = 1e-8
        th_hat = torch.linalg.solve(X.T @ X + lam * torch.eye(2 * l + 1), X.T @ y).T
        assert torch.allclose(th_hat, th_target, atol=1e-4)
