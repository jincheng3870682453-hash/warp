"""Unit tests for visual phase crystallization & Windows-safe multiprocessing."""

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'research'))
sys.path.insert(0, str(ROOT))

import jepa_phase_physics as jp  # noqa: E402
import visual_phase_crystallization as vp  # noqa: E402


def _tiny_pool_probe(x):
    return x * 2, torch.get_num_threads()


class TestVisualPhase(unittest.TestCase):
    def test_render_views_shapes_and_nuisance(self):
        s = np.array([[0, 1, 2, 0], [0, 1, 2, 0], [2, 1, 0, 2]], dtype=np.int64)
        imgs = vp.render_views(s, np.random.default_rng(7), img_size=32)
        self.assertEqual(imgs.shape, (3, 3, 32, 32))
        self.assertTrue(np.all(imgs >= 0.0) and np.all(imgs <= 1.0))
        same_state_diff = float(np.abs(imgs[0] - imgs[1]).mean())
        diff_state_diff = float(np.abs(imgs[0] - imgs[2]).mean())
        self.assertGreater(same_state_diff, 0.02)
        self.assertGreater(diff_state_diff, same_state_diff)

    def test_state_index_bijection(self):
        s = torch.from_numpy(vp.STATE_TABLE)
        idx = vp.state_to_index(s)
        self.assertEqual(len(set(idx.tolist())), 81)
        self.assertEqual(min(idx.tolist()), 0)
        self.assertEqual(max(idx.tolist()), 80)

    def test_losses_backward_all_regularizers(self):
        torch.manual_seed(0)
        model = vp.VisualPhaseJEPA(n_slots=4, l=8)
        x = torch.rand(12, 3, 32, 32)
        a = torch.randint(0, 2, (12, 4)).float()
        for reg, w in [('sigreg', 0.1), ('mom2', 0.03), ('vic', 0.03), ('logdet', 0.03),
                       ('hard_nce', 0.1), ('soft_nce', 0.1), ('bare', 0.0)]:
            z0 = model.encode(x)
            pred = model.cell(z0, a)
            target = model.encode(x).detach()
            loss = vp.compute_visual_loss(reg, w, pred, target, z0, 0.0)
            self.assertTrue(torch.isfinite(loss), msg=reg)
            loss.backward()
            model.zero_grad(set_to_none=True)

    def test_pool_spawn_context_and_thread_limit(self):
        prev = os.environ.get('WARP_MP_CONTEXT')
        os.environ['WARP_MP_CONTEXT'] = 'spawn'
        try:
            with jp._make_pool(2) as pool:
                res = pool.map(_tiny_pool_probe, [3, 4])
            self.assertEqual([r[0] for r in res], [6, 8])
            self.assertEqual([r[1] for r in res], [1, 1])
        finally:
            if prev is None:
                os.environ.pop('WARP_MP_CONTEXT', None)
            else:
                os.environ['WARP_MP_CONTEXT'] = prev

    def test_smoke_run_one_end_to_end(self):
        torch.set_num_threads(2)
        world = vp.VisualTernaryWorld(device='cpu', n_pool=8, img_size=32)
        job = ('sigreg', 0.1, 'scratch', 0, 16, 4, 32, 16, 16)
        row = vp.run_one(job, world, 'cpu', amp=False, save_ckpt_dir=None)
        self.assertEqual(row['tag'], 'sigreg_w0.1_scratch_s0')
        for key in ('z_readout', 'factor_acc', 'same_state_cos', 'erank', 'k_topo',
                    'topo_width', 'km_ari', 'plan_succ', 'g_overlap', 'angle_dev_deg',
                    'g_add_r2', 'angle_mean_deg'):
            self.assertIn(key, row)
            self.assertTrue(np.isfinite(row[key]), msg=key)

    def test_group_geometry_equilateral_vs_collinear(self):
        # Build 4 orthogonal 2D planes with exact C3 equilateral triples -> g_add_r2=1, angle_dev~0
        rng = np.random.default_rng(0)
        Q, _ = np.linalg.qr(rng.normal(size=(32, 32)))
        dirs = Q[:8].reshape(4, 2, 32)  # 4 mutually orthogonal 2D subspaces
        Z = np.zeros((81, 32))
        for idx, s in enumerate(vp.STATE_TABLE):
            for f in range(4):
                th = 2 * np.pi * s[f] / 3.0
                Z[idx] += 5.0 * (np.cos(th) * dirs[f][0] + np.sin(th) * dirs[f][1])
        g = vp.slot_group_geometry(Z.reshape(81, 4, 8), l=8)
        self.assertAlmostEqual(g['g_add_r2'], 1.0, places=4)
        self.assertAlmostEqual(g['angle_mean_deg'], 120.0, places=1)
        self.assertLess(g['angle_dev_deg'], 0.5)
        self.assertLess(g['g_overlap'], 1e-4)
        # Collinear triples (-v, 0, +v) must NOT give angle_dev_deg == 0 (old averaging bug)
        Zc = np.zeros((81, 32))
        for idx, s in enumerate(vp.STATE_TABLE):
            for f in range(4):
                Zc[idx] += (float(s[f]) - 1.0) * dirs[f][0] * 3.0
        gc = vp.slot_group_geometry(Zc.reshape(81, 4, 8), l=8)
        self.assertGreater(gc['angle_dev_deg'], 20.0)

    def test_expanded_preset_and_parallel_pool(self):
        import multiprocessing as mp
        cfg = vp.get_preset('expanded')
        self.assertIn(('hard_nce', 1.0), cfg['targets'])
        self.assertIn(('hard_nce', 3.0), cfg['targets'])
        # Verify spawn context worker initializer/run roundtrip on CPU (2 tiny jobs)
        jobs = [('sigreg', 0.1, 'scratch', 0, 8, 2, 16, 8, 8)]
        ctx = mp.get_context('spawn')
        with ctx.Pool(1, initializer=vp._worker_init, initargs=('cpu',)) as pool:
            rows = pool.map(vp._worker_run, [(j, 'cpu', False, 1e-3, None) for j in jobs])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['tag'], 'sigreg_w0.1_scratch_s0')


if __name__ == '__main__':
    unittest.main()
