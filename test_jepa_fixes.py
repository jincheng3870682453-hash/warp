"""Unit tests for the v0.5 JEPA audit fixes (dataset split prototypes, action bias, metrics)."""
import os
import sys
import unittest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'research'))
from warp import BilinearActionCell
from warpjepa.data import SyntheticMultimodalDataset, make_batch
from warpjepa.model import build_model
from warpjepa.train import cross_modal_nce, evaluate_model
import warp_mixed_observation as wmo


class TestDatasetPrototypeFix(unittest.TestCase):
    def test_train_eval_share_class_prototypes_by_default(self):
        tr = SyntheticMultimodalDataset(n=64, seed=0, vocab=32)
        ev = SyntheticMultimodalDataset(n=32, seed=999, vocab=32)
        self.assertTrue(torch.equal(tr.vision_tpl, ev.vision_tpl))
        self.assertTrue(torch.equal(tr.token_tpl, ev.token_tpl))
        self.assertTrue(torch.equal(tr.video_tpl, ev.video_tpl))

    def test_sample_noise_is_independent_across_splits(self):
        tr = SyntheticMultimodalDataset(n=64, seed=0, vocab=32)
        ev = SyntheticMultimodalDataset(n=64, seed=999, vocab=32)
        i = int(torch.where(tr.labels == ev.labels)[0][0])
        # same class label: prototype cancels out, residual noise must differ
        d_tr = tr[i]['vision'] - tr.vision_tpl[tr.labels[i]]
        d_ev = ev[i]['vision'] - ev.vision_tpl[ev.labels[i]]
        self.assertGreater(torch.norm(d_tr - d_ev).item(), 1e-3)

    def test_legacy_split_bug_reproducible(self):
        tr = SyntheticMultimodalDataset(n=8, seed=0, vocab=32, prototype_shared=False)
        ev = SyntheticMultimodalDataset(n=8, seed=999, vocab=32, prototype_shared=False)
        self.assertFalse(torch.equal(tr.vision_tpl, ev.vision_tpl))
        self.assertFalse(torch.equal(tr.token_tpl, ev.token_tpl))


class TestActionBiasCell(unittest.TestCase):
    def test_zero_init_is_identity_and_has_no_offsets_by_default(self):
        cell_default = BilinearActionCell(4, 3)
        self.assertNotIn('offsets', dict(cell_default.named_parameters()))
        keys = list(cell_default.state_dict().keys())
        self.assertEqual(len(keys), 8)  # 4 base + 4 effects

        cell = BilinearActionCell(4, 3, action_bias=True)
        z = torch.randn(5, 4, 3)
        a = torch.randint(0, 2, (5, 4)).float()
        self.assertTrue(torch.allclose(cell(z, a), z, atol=1e-6))

    def test_offsets_affect_output_and_group_lasso(self):
        cell = BilinearActionCell(2, 3, num_actions=2, action_bias=True)
        z = torch.zeros(4, 2, 3)
        a = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
        cell.offsets[0].data[0, 1] = 2.0
        out = cell(z, a)
        self.assertAlmostEqual(out[0, 0, 1].item(), 2.0, places=5)
        self.assertAlmostEqual(out[3, 0, 1].item(), 0.0, places=5)
        self.assertGreater(cell.action_column_norms()[0, 0].item(), 1.99)
        self.assertAlmostEqual(cell.group_lasso().item(), cell.action_column_norms().sum().item(), places=5)


class TestNCEAndMetrics(unittest.TestCase):
    def test_cross_modal_nce_modes_backward(self):
        torch.manual_seed(0)
        for mode in ('instance', 'soft_target'):
            pred = torch.randn(16, 32, requires_grad=True)
            tgt = torch.randn(16, 32)
            loss = cross_modal_nce({'vision->text': pred, 'text->vision': pred}, {'text': tgt, 'vision': tgt}, temp=0.1, mode=mode)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            self.assertTrue(torch.isfinite(pred.grad).all().item())
            self.assertGreater(pred.grad.norm().item(), 0.0)

    def test_readout_probe_separates_representation_and_prediction(self):
        import numpy as np
        q = wmo.mixing_matrix(4, seed=991)
        tr, te = wmo.make_split(4, q, seed=123, n_train=64, n_test=260)
        torch.manual_seed(0)
        m = wmo.BilinearMixedWARP(4, 12, action_bias=True)
        rp = wmo.readout_probe(m, tr, te, 4)
        for key in ('readout_all_exact', 'z_readout_all_exact', 'znext_readout_all_exact'):
            self.assertIn(key, rp)
            self.assertTrue(0.0 <= rp[key] <= 1.0)

    def test_evaluate_model_returns_new_retrieval_views(self):
        torch.manual_seed(0)
        model = build_model(d=16, vocab=32)
        cfg = dict(d=16, vocab=32, n_train=16, n_eval=16, seed=0)
        ev = evaluate_model(model, cfg)
        for k in ('retrieval', 'retrieval_target', 'retrieval_raw', 'retrieval_summary'):
            self.assertIn(k, ev)
        self.assertEqual(len(ev['retrieval']), 12)
        self.assertEqual(len(ev['retrieval_target']), 12)


if __name__ == '__main__':
    unittest.main()
