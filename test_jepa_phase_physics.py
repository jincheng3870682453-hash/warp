"""Unit tests for JEPA latent-phase physics module (v0.7)."""
import math
import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'research'))

from jepa_phase_physics import (  # noqa: E402
    measure_forces, topo_lindemann, smooth_mom2_loss, logdet_loss,
    vic_hinge_exact, make_world_and_model, PhaseJEPA, GaussianStateWorld,
    crystal_metrics, group_representation_metrics, encoder_weight_norms,
    make_discrete_world_and_model, train_steps, MLPJEPA,
)


class TestRestoringForceExponents(unittest.TestCase):
    def test_euler_homogeneity_exponents(self):
        # Smooth quadratic/characteristic-function losses: alpha = +1
        # Exact std hinge: alpha = 0; log-det barrier: alpha = -1
        out = measure_forces(num_proj=256)
        self.assertAlmostEqual(out['sigreg']['alpha'], 1.0, delta=0.1)
        self.assertAlmostEqual(out['mom2']['alpha'], 1.0, delta=0.1)
        self.assertAlmostEqual(out['vic_hinge_exact']['alpha'], 0.0, delta=0.1)
        self.assertAlmostEqual(out['logdet']['alpha'], -1.0, delta=0.1)

    def test_even_smooth_regularizer_has_zero_gradient_at_collapse(self):
        torch.manual_seed(0)
        # At exact collapse z_c = 0, analytic gradient of mom2 and SIGReg is 0
        z = torch.zeros(64, 4, 4, requires_grad=True)
        loss = smooth_mom2_loss(z)
        g, = torch.autograd.grad(loss, z)
        self.assertLess(g.abs().max().item(), 1e-8)
        # Log-det gradient at collapsed covariance is large (barrier divergence)
        z2 = (torch.randn(64, 4, 4) * 1e-4).requires_grad_(True)
        l2 = logdet_loss(z2, ridge=1e-12)
        g2, = torch.autograd.grad(l2, z2)
        self.assertGreater(g2.norm().item(), 10.0)


class TestTopologicalOrderParameters(unittest.TestCase):
    def _cloud_from_centroids(self, centroids, noise, per=6, seed=0):
        g = torch.Generator().manual_seed(seed)
        cs = torch.tensor(centroids, dtype=torch.float32)
        pts = cs[:, None, :].expand(len(cs), per, -1).reshape(-1, len(cs[0]))
        pts = pts + noise * torch.randn(pts.shape, generator=g)
        return pts.numpy().astype(np.float64)

    def test_betti_plateau_recovers_eighty_one_clusters(self):
        # 81 well-separated points in 8D with tiny noise
        rng = np.random.default_rng(0)
        centroids = rng.normal(size=(81, 16)) * 10.0
        z = self._cloud_from_centroids(centroids, noise=0.01, per=4)
        tm = topo_lindemann(z)
        self.assertEqual(tm['k_topo'], 81)
        self.assertGreater(tm['topo_width'], 0.4)
        self.assertLess(tm['l_topo'], 0.05)

    def test_betti_plateau_recovers_three_clusters(self):
        centroids = [[10.0, 0.0, 0.0, 0.0], [-5.0, 8.6, 0.0, 0.0], [-5.0, -8.6, 0.0, 0.0]]
        centroids = [c + [0.0] * 12 for c in centroids]
        z = self._cloud_from_centroids(centroids, noise=0.02, per=8)
        tm = topo_lindemann(z)
        self.assertEqual(tm['k_topo'], 3)
        self.assertGreater(tm['topo_width'], 0.4)
        self.assertLess(tm['l_topo'], 0.05)

    def test_gaussian_fluid_has_small_lindemann_or_narrow_plateau(self):
        g = torch.Generator().manual_seed(3)
        z = torch.randn(81 * 4, 16, generator=g).numpy().astype(np.float64)
        tm = topo_lindemann(z)
        self.assertTrue(tm['topo_width'] < 0.35 or tm['l_topo'] > 0.2)


class TestWorldsAndModel(unittest.TestCase):
    def test_discrete_model_forward_shapes(self):
        world, model = make_world_and_model('discrete', seed=0)
        x = world.obs(torch.zeros(16, 4, dtype=torch.long))
        z = model.encode(x)
        self.assertEqual(tuple(z.shape), (16, 4, 4))
        a = torch.ones(16, 4)
        zh = model.cell(z, a)
        self.assertEqual(tuple(zh.shape), (16, 4, 4))

    def test_gaussian_world_shape(self):
        w = GaussianStateWorld(seed=0)
        s = torch.zeros(8, 4)
        x = w.obs(s)
        self.assertEqual(tuple(x.shape), (8, 36))


class _ExactTriangleEncoder(torch.nn.Module):
    """Maps noiseless orthogonal one-hot observations to 4 orthogonal C3 triangles.

    When target=True, every factor state is advanced by +1 mod 3 (a 120 deg rotation
    on that factor's plane), mimicking exact group-equivariant target embeddings.
    """
    k, l = 4, 4

    def __init__(self, world):
        super().__init__()
        self.Q = world.Q

    def encode(self, x, target=False):
        n = x.shape[0]
        oh = (x @ self.Q).reshape(n, 4, 3)
        idx = oh.argmax(-1)  # (n, 4)
        out = torch.zeros(n, 16)
        for i in range(4):
            k = idx[:, i].float() + (1.0 if target else 0.0)
            th = 2.0 * math.pi * k / 3.0
            out[:, 4 * i] = torch.cos(th)
            out[:, 4 * i + 1] = torch.sin(th)
        return out.reshape(n, 4, 4)


class TestPhaseMetricsAndGroupStructure(unittest.TestCase):
    def test_crystal_metrics_exact_partition_bounds(self):
        from jepa_collapse_geometry_audit import NoisyMixedWorld
        world = NoisyMixedWorld(q_seed=991, sigma_n=0.0, d_nuis=0, seed=0)
        model = _ExactTriangleEncoder(world)
        cm = crystal_metrics(model, world, m_per_state=8, do_kmeans=True)
        self.assertLessEqual(cm['r2_state'], 1.0 + 1e-6)
        self.assertGreater(cm['r2_state'], 0.999)
        self.assertLess(cm['within_rms_state'], 1e-4)
        self.assertEqual(cm['km_ari'], 1.0)
        self.assertEqual(cm['km_purity'], 1.0)

    def test_group_representation_on_exact_c3_structure(self):
        from jepa_collapse_geometry_audit import NoisyMixedWorld
        world = NoisyMixedWorld(q_seed=991, sigma_n=0.0, d_nuis=0, seed=0)
        model = _ExactTriangleEncoder(world)
        gm = group_representation_metrics(model, world, m_per=8, target=True)
        self.assertGreater(gm['g_add_r2'], 0.999)
        self.assertLess(gm['g_overlap'], 1e-4)
        self.assertLess(gm['g_angle_std'], 1e-4)
        self.assertLess(gm['g_norm_cv'], 1e-6)
        self.assertAlmostEqual(gm['g_eig_mod_mean'], 1.0, places=4)
        self.assertLess(gm['g_root_err_deg'], 0.05)
        self.assertLess(gm['g_sval9_over_sval8'], 1e-4)

    def test_encoder_weight_norms_noise_pruning_ratio(self):
        world, model = make_discrete_world_and_model(sigma_n=3.0, seed=0)
        with torch.no_grad():
            for m in model.enc:
                m.weight[:, :12] *= 10.0
                m.weight[:, 12:] *= 0.01
        wn = encoder_weight_norms(model, signal_dim=12)
        self.assertGreater(wn['per_channel_weight_ratio'], 100.0)

    def test_train_steps_and_mlp_forward_smoke(self):
        torch.manual_seed(0)
        world, model = make_discrete_world_and_model(sigma_n=1.0, seed=0)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        hist = train_steps(model, world, opt, 'hard_nce', 1.0, steps=20, track=True, eval_every=10)
        self.assertTrue(all(math.isfinite(h['loss']) for h in hist))
        self.assertTrue(torch.isfinite(torch.stack([p.norm() for p in model.parameters()]).mean()))

        mlp = MLPJEPA(obs_dim=36, hidden=32, k=4, l=4)
        x = torch.randn(7, 36)
        z0 = mlp.encode(x)
        zt = mlp.encode(x, target=True)
        self.assertEqual(tuple(z0.shape), (7, 4, 4))
        before = [p.clone() for p in mlp.ttrunk.parameters()]
        with torch.no_grad():
            for p in mlp.trunk.parameters():
                p.add_(0.5)
        mlp.ema(0.5)
        after = list(mlp.ttrunk.parameters())
        self.assertTrue(any(not torch.allclose(b, a) for b, a in zip(before, after)))


if __name__ == '__main__':
    unittest.main()
