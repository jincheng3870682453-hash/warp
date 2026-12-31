"""Unit tests for the v0.3 bilinear WARP cell and its smallest mixed-observation run."""
import unittest
import torch
from warp import BilinearActionCell


PLUS = torch.tensor([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
MINUS = torch.tensor([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])


class TestBilinearWARP(unittest.TestCase):
    def test_identity_initialization(self):
        cell = BilinearActionCell(2, 3)
        z = torch.randn(4, 2, 3)
        a = torch.randint(0, 2, (4, 2)).float()
        self.assertTrue(torch.allclose(cell(z, a), z))
        self.assertEqual(cell.group_lasso().item(), 0.0)

    def test_exact_independent_action_dynamics(self):
        cell = BilinearActionCell(2, 3)
        with torch.no_grad():
            cell.base[0].copy_(PLUS)
            cell.base[1].copy_(MINUS)
            cell.effects[0][0].copy_(MINUS - PLUS)  # action 0: factor 0 + -> -
            cell.effects[1][1].copy_(PLUS - MINUS)  # action 1: factor 1 - -> +
        states = torch.tensor([[s0, s1] for s0 in range(3) for s1 in range(3)])
        actions = torch.tensor([[a0, a1] for a0 in range(2) for a1 in range(2)])
        s = states.repeat_interleave(4, dim=0)
        a = actions.repeat(9, 1).float()
        z = torch.nn.functional.one_hot(s, 3).float()
        got = cell(z, a).argmax(-1)
        expected = torch.stack([(s[:, 0] + 1 - 2 * a[:, 0].long()) % 3,
                                (s[:, 1] - 1 + 2 * a[:, 1].long()) % 3], dim=1)
        self.assertTrue(torch.equal(got, expected))

    def test_mixed_observation_training_smoke(self):
        from research.cawm.warp_mixed_observation import (BilinearMixedWARP, LOSS_VARIANTS,
                                                     evaluate, mixing_matrix, make_split, train)
        torch.set_num_threads(1)
        torch.manual_seed(0)
        k = 2
        q = mixing_matrix(k)
        train_data, test_data = make_split(k, q, seed=123, n_train=16, n_test=12)
        model = BilinearMixedWARP(k, k * 3)
        train(model, LOSS_VARIANTS['sparse_only'], train_data, steps=1200, seed=0, lr=3e-3)
        metrics = evaluate(model, test_data, q)
        self.assertGreaterEqual(metrics['all_exact'], 0.95, metrics)
        gates = model.cell.action_column_norms()
        # Slot order is arbitrary in the mixed-observation setting; accept a permutation.
        selectivity = gates.max(dim=1).values.sum() / gates.sum()
        self.assertGreater(selectivity.item(), 0.8, gates)
        self.assertEqual(len(set(gates.argmax(dim=1).tolist())), 2, gates)


if __name__ == '__main__':
    unittest.main()
