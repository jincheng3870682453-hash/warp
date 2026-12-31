"""Unit tests for public-code-inspired regularizers (SIGReg and canonical capacity)."""
import unittest
import torch
from research.cawm.warp_regularizers import sigreg_loss, canonical_capacity_fraction, sadl_mincut_penalty


class TestRegularizers(unittest.TestCase):
    def test_sigreg_penalizes_collapse_and_low_rank(self):
        torch.manual_seed(0)
        g = torch.randn(128, 12)
        collapsed = torch.zeros_like(g)
        low_rank = torch.randn(128, 2) @ torch.randn(2, 12)
        lg, lc, ll = sigreg_loss(g, 64).item(), sigreg_loss(collapsed, 64).item(), sigreg_loss(low_rank, 64).item()
        self.assertGreater(lc, 5 * lg, (lc, lg))
        self.assertGreater(ll, 2 * lg, (ll, lg))

    def test_canonical_capacity_high_for_identity_low_for_independent(self):
        torch.manual_seed(0)
        h = torch.randn(128, 12); z = torch.randn(128, 12); ind = torch.randn(128, 12)
        self.assertGreater(canonical_capacity_fraction(h, h).item(), 0.9)
        self.assertLess(canonical_capacity_fraction(ind, z).item(), 0.6)

    def test_sadl_bridge_inactive_for_lossless_channel(self):
        torch.manual_seed(0)
        h = torch.randn(128, 12); z = torch.randn(128, 12); ind = torch.randn(128, 12)
        self.assertLess(sadl_mincut_penalty(h, h).item(), 1e-4)
        self.assertGreater(sadl_mincut_penalty(ind, z).item(), 0.05)


if __name__ == '__main__':
    unittest.main()
