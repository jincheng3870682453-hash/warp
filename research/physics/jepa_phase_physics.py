"""JEPA latent-phase physics (v0.7, 2026-12-25).

Self-contained experimental module for the model-level phase-transition study:
restoring-force exponents, discrete crystallization, topological order parameters,
C_3 group-representation self-organization, hysteresis, self-unlearning, and
contrastive nucleation / catalytic phase control.

Motivation and theoretical primitives
-------------------------------------
1. Restoring-force exponent alpha. Along a radial contraction coordinate
   z(delta) = delta * g (g centered, directions fixed), the generalized restoring
   force is F(delta) = -dL/ddelta = -<grad_z L, g> (exact directional derivative).
   For any twice-differentiable regularizer that is reflection-even on centered
   latents, R(-z_c) = R(z_c), we have grad R(0) = 0 and hence F(delta) ~ delta
   (alpha = +1). By Euler's theorem for homogeneous energies E ~ delta^p,
   F(delta) ~ delta^{p-1}: unsmoothed std-hinge (p=1) gives alpha = 0 (constant
   force), log-det barrier (p=0) gives alpha = -1 (divergent barrier). SIGReg's
   Epps-Pulley characteristic-function loss is smooth and even, so alpha = +1.

2. Label-free topological order parameters (topo_lindemann):
   - k_topo / topo_width: Betti-0 dominant plateau height and relative log-scale
     width from single-linkage clustering (no cluster count k prescribed).
     Discrete-state crystals plateau at powers of 3 (3^m for m preserved ternary
     factors); Gaussian-noise fluids have no wide plateau.
   - l_topo: Lindemann ratio = within-topological-cluster RMS / median nearest-
     neighbor cluster-centroid distance (computed on topological clusters, not
     raw state labels, so duplicate collapsed centroids do not degenerate it).

3. Prior-symmetry matching. A deterministic encoder maps a discrete state variable
   to a discrete random variable. Matching a continuous Gaussian prior (SIGReg) on
   a discrete 81-state world can therefore only be achieved by injecting continuous
   observation noise into latents (Gaussian noise fluid P1) or overlapping levels.
   Contrastive InfoNCE on predicted vs target latents instead crystallizes 81
   discrete symbols: unsupervised KMeans(k=81) ARI = 1.0, effective rank ~ 8
   (intrinsic dimension of 4 ternary factors), and C_3 group-representation geometry
   (four orthogonal 2D factor subspaces, 120-degree equilateral triangles, unit-root
   transition spectra). For nonlinear MLP encoders additive centroid structure
   (add_r2 ~ 1) is also emergent rather than an architectural identity.

Reproduction CLI (all parts write JSON under --out-dir):
    python -m research.physics.jepa_phase_physics --part forces --out-dir results
    python -m research.physics.jepa_phase_physics --part crystal --workers 4 --out-dir results
    python -m research.physics.jepa_phase_physics --part all --workers 4 --out-dir results
    python -m research.physics.jepa_phase_physics --part blind,sustain --workers 4 --out-dir results

Note on numerical fidelity: all discrete-world runs share the exact primitives
(NoisyMixedWorld, JEPAPlannerModel, step_env, make_trajectories, linear_readout_heldout,
closed_loop_mpc) from jepa_collapse_geometry_audit.py. Results can vary at the
third decimal place if evaluation order changes because world observation noise
draws advance world.gen; evaluation helpers here reset/seed world noise explicitly
where noted so saved JSONs are deterministic for fixed job order.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from warp import BilinearActionCell, predictive_infonce, vicreg_loss  # noqa: E402,F401
from research.cawm.warp_regularizers import sigreg_loss  # noqa: E402
from research.physics.jepa_collapse_geometry_audit import (  # noqa: E402
    NoisyMixedWorld, JEPAPlannerModel, step_env, make_trajectories,
    linear_readout_heldout, closed_loop_mpc,
)

DiscreteTernaryWorld = NoisyMixedWorld


class PhaseJEPA(JEPAPlannerModel):
    """Backward-compatible alias subclass of JEPAPlannerModel (4 slots x l dims)."""


# ---------------------------------------------------------------------------
# Regularizers & loss
# ---------------------------------------------------------------------------
def smooth_mom2_loss(z):
    """Quartic smooth polynomial in inner products (alpha = +1 near collapse)."""
    z = z.reshape(z.shape[0], -1).float()
    z = z - z.mean(0, keepdim=True)
    var = z.var(0, unbiased=False)
    lvar = ((1.0 - var) ** 2).mean()
    cov = (z.T @ z) / z.shape[0]
    off = cov - torch.diag(torch.diag(cov))
    return lvar + (off ** 2).mean()


def vic_hinge_loss(z):
    """VICReg-style variance hinge + covariance decorrelation (hinge alpha = 0)."""
    z = z.reshape(z.shape[0], -1).float()
    z = z - z.mean(0, keepdim=True)
    std = torch.sqrt(z.var(0, unbiased=False) + 1e-4)
    v = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return v + (off ** 2).mean()


def vic_hinge_exact(z):
    """Unregularized-std hinge (exact Euler p=1 homogeneity, alpha = 0)."""
    z = z.reshape(z.shape[0], -1).float()
    z = z - z.mean(0, keepdim=True)
    return F.relu(1.0 - z.std(0)).mean()


def logdet_loss(z, ridge=1e-4):
    """Log-determinant covariance barrier (SADL log(q/k) family; alpha ~ -1)."""
    z = z.reshape(z.shape[0], -1).float()
    z = z - z.mean(0, keepdim=True)
    cov = (z.T @ z) / z.shape[0] + ridge * torch.eye(z.shape[1])
    return -torch.linalg.slogdet(cov)[1] / z.shape[1]


REG_FNS = {
    'sigreg': sigreg_loss,
    'mom2': smooth_mom2_loss,
    'vic': vic_hinge_loss,
    'logdet': logdet_loss,
}


def compute_loss(reg, w, pred, target, z0, sparse):
    mse1 = F.mse_loss(pred, target)
    if reg == 'bare':
        return mse1 + sparse
    if reg == 'hard_nce':
        return mse1 + w * predictive_infonce(pred, target, soft=False) + sparse
    if reg == 'soft_nce':
        return mse1 + w * predictive_infonce(pred, target, soft=True) + sparse
    return mse1 + w * REG_FNS[reg](z0) + sparse


# ---------------------------------------------------------------------------
# 1. Exact restoring-force curves F(delta) = -dL/ddelta
# ---------------------------------------------------------------------------
def measure_forces(num_proj=512, device_seed=42):
    torch.set_num_threads(1)
    torch.manual_seed(device_seed)
    B, K, L = 256, 4, 4
    g0 = torch.randn(B, K, L)
    g = g0 - g0.mean(0, keepdim=True)
    deltas = np.logspace(-5, 0, 40)

    def sig_fixed(z):
        torch.manual_seed(42)
        return sigreg_loss(z, num_proj=num_proj)

    def logdet_pure(z):
        zc = z.reshape(len(z), -1)
        zc = zc - zc.mean(0)
        cov = zc.T @ zc / len(zc) + 1e-12 * torch.eye(zc.shape[1])
        return -torch.linalg.slogdet(cov)[1] / zc.shape[1]

    specs = [
        ('sigreg', 'SIGReg (centered)', sig_fixed),
        ('vic_hinge_exact', 'VICReg std-hinge exact (centered)', vic_hinge_exact),
        ('logdet', 'LogDet barrier (centered)', logdet_pure),
        ('mom2', 'Smooth mom2 (centered)', smooth_mom2_loss),
    ]
    out = {}
    for key, label, fn in specs:
        Fs = []
        for d in deltas:
            z = (d * g).detach().requires_grad_(True)
            loss = fn(z)
            grad, = torch.autograd.grad(loss, z)
            Fs.append(-float((grad * g).sum()))
        Fd = np.array(Fs)
        m = (deltas > 1e-4) & (deltas < 1e-2) & (np.abs(Fd) > 1e-30)
        alpha = float(np.polyfit(np.log(deltas[m]), np.log(np.abs(Fd[m])), 1)[0])
        out[key] = dict(label=label, alpha=round(alpha, 4),
                        deltas=deltas.tolist(), forces=Fd.tolist())
    return out


# ---------------------------------------------------------------------------
# Continuous Gaussian state world (prior-matching control)
# ---------------------------------------------------------------------------
class GaussianStateWorld:
    """Continuous AR(1) Gaussian world with matched observation geometry.

    Stationary std s_scale is estimated with a private deterministic generator so
    world construction never consumes or depends on global torch RNG state.
    """
    def __init__(self, q_seed=991, sigma_n=3.0, seed=0):
        rng = np.random.default_rng(q_seed)
        self.W_obs = torch.tensor(rng.normal(size=(12, 4)), dtype=torch.float32)
        self.W_obs = self.W_obs / torch.linalg.norm(self.W_obs, dim=0, keepdim=True)
        m = torch.tensor(rng.normal(size=(4, 4)), dtype=torch.float32)
        u, _, vt = torch.linalg.svd(m)
        self.M = 0.8 * (u @ vt)
        self.B = torch.tensor(rng.normal(size=(4, 4)), dtype=torch.float32) * 0.35
        self.sigma_e = 0.35
        self.sigma_n = sigma_n
        self.gen = torch.Generator().manual_seed(seed * 7 + 13)
        self.obs_dim = 36
        wg = torch.Generator().manual_seed(seed * 13 + 5)
        s = torch.zeros(4)
        vals = []
        for t in range(2000):
            a = (torch.rand(4, generator=wg) > 0.5).float()
            s = self.M @ s + self.B @ (a - 0.5) + self.sigma_e * torch.randn(4, generator=wg)
            if t > 1000:
                vals.append(s)
        self.s_scale = torch.stack(vals).std(0)
        self.s_scale_inv = 1.0 / self.s_scale

    def normalize(self, s):
        return s * self.s_scale_inv

    def obs(self, s_raw):
        s = self.normalize(s_raw)
        x_sig = s @ self.W_obs.T
        noise = torch.randn(*s.shape[:-1], 24, generator=self.gen) * self.sigma_n
        return torch.cat([x_sig, noise], dim=-1)


def make_trajectories_gauss(world, n_traj=512, T=14, seed=0):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(n_traj, 4, generator=g) * (1.0 / world.s_scale_inv)
    xs, acts = [], []
    for _ in range(T + 4):
        xs.append(world.obs(s))
        a = torch.randint(0, 2, (n_traj, 4), generator=g).float()
        acts.append(a)
        s = s @ world.M.T + (a - 0.5) @ world.B.T + world.sigma_e * torch.randn(n_traj, 4, generator=g)
    return torch.stack(xs, 1), torch.stack(acts, 1)


# ---------------------------------------------------------------------------
# World/model factories & training (bitwise-compatible with common_exp.py)
# ---------------------------------------------------------------------------
def make_discrete_world_and_model(q_seed=991, sigma_n=3.0, seed=0):
    torch.manual_seed(seed)
    world = NoisyMixedWorld(q_seed=q_seed, sigma_n=sigma_n,
                            d_nuis=24 if sigma_n > 0 else 0, seed=seed * 100 + 37)
    model = JEPAPlannerModel(world.obs_dim, k=4, l=4)
    return world, model


def make_world_and_model(world_kind='discrete', q_seed=991, sigma_n=3.0, seed=0):
    if world_kind == 'discrete':
        return make_discrete_world_and_model(q_seed=q_seed, sigma_n=sigma_n, seed=seed)
    torch.manual_seed(seed)
    world = GaussianStateWorld(q_seed=q_seed, sigma_n=sigma_n, seed=seed)
    model = JEPAPlannerModel(world.obs_dim, k=4, l=4)
    return world, model


def train_steps(model, world, opt, reg, w, steps, batch_size=128, lr=3e-3,
                t_range=(0, 12), track=False, eval_every=200, seed=0,
                ema_decay=0.99, weight_decay_sparse=2e-3, world_kind='discrete'):
    torch.set_num_threads(1)
    if world_kind == 'gauss':
        torch.manual_seed(seed)
        if not hasattr(model, '_X_cache'):
            model._X_cache = make_trajectories_gauss(world, n_traj=512, T=14, seed=1000 + seed)
    else:
        if not hasattr(model, '_X_cache'):
            model._X_cache = make_trajectories(world, n_traj=512, T=14, seed=1000 + seed)
    X, A = model._X_cache
    n = X.shape[0]
    hist = []
    for step in range(steps):
        b = torch.randint(0, n, (batch_size,))
        t0 = torch.randint(t_range[0], t_range[1], (batch_size,))
        z0 = model.encode(X[b, t0])
        pred = model.cell(z0, A[b, t0])
        with torch.no_grad():
            target = model.encode(X[b, t0 + 1], target=True)
        sparse = weight_decay_sparse * model.cell.group_lasso()
        loss = compute_loss(reg, w, pred, target, z0, sparse)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        model.ema(ema_decay)
        if track and ((step + 1) % eval_every == 0 or step == 0):
            with torch.no_grad():
                s = torch.randint(0, 3, (512, 4), generator=torch.Generator().manual_seed(55))
                zs = model.encode(world.obs(s)).reshape(512, -1)
                zstd = float(zs.std(0).mean())
            hist.append(dict(step=step + 1, loss=float(loss.item()),
                             mse=float(F.mse_loss(pred, target).item()),
                             zstd=round(zstd, 5)))
    return hist


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------
def fast_metrics(model, world, variant='jepa', mpc_ep=256, n_cand=512):
    d = linear_readout_heldout(model, world, n_samples=1200)
    with torch.no_grad():
        s = torch.randint(0, 3, (1000, 4), generator=torch.Generator().manual_seed(55))
        z = model.encode(world.obs(s)).reshape(1000, -1)
        zstd = float(z.std(0).mean())
        zt = model.encode(world.obs(s), target=True).reshape(1000, -1)
        tstd = float(zt.std(0).mean())
    p = closed_loop_mpc(model, world, variant, n_ep=mpc_ep, n_cand=n_cand)
    return dict(z_readout=d['z_readout'], erank=d['erank'],
                same_state_cos=d['same_state_cos'], zstd=round(zstd, 5),
                tstd=round(tstd, 5), **p)


def topo_lindemann(z):
    """Label-free Betti-0 dominant plateau & Lindemann ratio from latent points.

    z: (81*m, D) numpy array with samples ordered as m consecutive draws per state
    (ordering is not used by the algorithm itself, only grouping by proximity).
    """
    Z = linkage(pdist(z), method='single')
    md = Z[:, 2]
    ths = np.geomspace(max(np.percentile(md, 40), 1e-12), md.max() * 1.05 + 1e-12, 200)
    counts = [int(fcluster(Z, t=th, criterion='distance').max()) for th in ths]
    best_len, best_c, best_th, cur_len, prev_c, prev_th = 0, 0, ths[0], 0, -1, ths[0]
    for th, c in zip(ths, counts):
        if c == prev_c:
            cur_len += 1
        else:
            if cur_len > best_len:
                best_len, best_c, best_th = cur_len, prev_c, prev_th
            cur_len, prev_c, prev_th = 1, c, th
    if cur_len > best_len:
        best_len, best_c, best_th = cur_len, prev_c, prev_th
    labels = fcluster(Z, t=best_th, criterion='distance')
    u_lab, inv = np.unique(labels, return_inverse=True)
    k = len(u_lab)
    mu = np.stack([z[inv == j].mean(0) for j in range(k)], 0)
    within_rms = float(np.sqrt(sum(((z[inv == j] - mu[j]) ** 2).sum() for j in range(k)) / len(z)))
    if k > 1:
        dmat = np.sqrt(((mu[:, None] - mu[None]) ** 2).sum(-1))
        np.fill_diagonal(dmat, np.inf)
        nn_dist = float(np.median(dmat.min(1)))
        l_topo = within_rms / max(nn_dist, 1e-12)
    else:
        nn_dist, l_topo = 0.0, 999.0
    return dict(k_topo=k, topo_width=round(best_len / 200, 4),
                l_topo=round(float(l_topo), 5), within_rms=round(within_rms, 5),
                nn_dist=round(nn_dist, 5))


@torch.no_grad()
def topo_on_model(model, world):
    states = torch.cartesian_prod(*[torch.arange(3) for _ in range(4)])
    m_per = 8
    s_all = states[:, None, :].expand(81, m_per, 4).reshape(-1, 4)
    z = model.encode(world.obs(s_all)).reshape(-1, model.k * model.l).numpy().astype(np.float64)
    return topo_lindemann(z)


def compact_eval(model, world, do_plan=True):
    d = linear_readout_heldout(model, world, n_samples=1000)
    with torch.no_grad():
        s = torch.randint(0, 3, (800, 4), generator=torch.Generator().manual_seed(55))
        z = model.encode(world.obs(s)).reshape(800, -1)
        zstd = float(z.std(0).mean())
    tm = topo_on_model(model, world)
    out = dict(z_readout=round(d['z_readout'], 4), factor_acc=d['factor_acc'],
               erank=d['erank'], zstd=round(zstd, 4),
               same_state_cos=d['same_state_cos'], **tm)
    if do_plan:
        p = closed_loop_mpc(model, world, 'jepa', n_ep=128, n_cand=256)
        out.update(p)
    return out


@torch.no_grad()
def crystal_metrics(model, world, m_per_state=24, seed=321, do_kmeans=True):
    """Label-free crystallization metrics (numerically stable, exact partition sums).

    Fixes two historical bugs from exploratory scripts: (a) between-state SS is
    weighted by cluster sample count m_per_state rather than number of states, and
    (b) within-state SS is summed directly over cluster residuals to avoid
    catastrophic cancellation producing tiny negative values.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score

    states = torch.cartesian_prod(*[torch.arange(3) for _ in range(4)])
    s_all = states[:, None, :].expand(81, m_per_state, 4).reshape(-1, 4)
    x_all = world.obs(s_all)
    z = model.encode(x_all).reshape(len(x_all), -1).numpy().astype(np.float64)
    uniq, inv = np.unique(s_all.numpy(), axis=0, return_inverse=True)
    k_true = len(uniq)
    z_mean = z.mean(0, keepdims=True)
    mu = np.stack([z[inv == j].mean(0) for j in range(k_true)], 0)
    counts = np.bincount(inv).astype(np.float64)
    ss_tot = float(((z - z_mean) ** 2).sum())
    ss_between = float((counts[:, None] * (mu - z_mean) ** 2).sum())
    ss_within = float(sum(((z[inv == j] - mu[j]) ** 2).sum() for j in range(k_true)))
    r2 = ss_between / max(ss_tot, 1e-12)
    within_rms = float(np.sqrt(ss_within / len(z)))
    d2 = ((mu[:, None, :] - mu[None, :, :]) ** 2).sum(-1)
    off = d2[~np.eye(k_true, dtype=bool)]
    med_between_d2 = float(np.median(off))
    sep_ratio = med_between_d2 / max(within_rms ** 2, 1e-12)
    zc = z - z_mean
    _, _, vt = np.linalg.svd(zc, full_matrices=False)
    pc = zc @ vt[:16].T
    sd = pc.std(0) + 1e-12
    kurt = float(np.mean(((pc / sd) ** 4).mean(0) - 3.0))
    out = dict(r2_state=round(r2, 5), sep_ratio=round(sep_ratio, 2),
               kurt=round(kurt, 3), within_rms_state=round(within_rms, 5))
    if do_kmeans:
        km = KMeans(n_clusters=k_true, n_init=5, random_state=0).fit(z)
        ari = float(adjusted_rand_score(inv, km.labels_))
        purity = 0.0
        for c in range(k_true):
            m = km.labels_ == c
            if m.any():
                _, cnts = np.unique(inv[m], return_counts=True)
                purity += cnts.max()
        out.update(km_ari=round(ari, 4), km_purity=round(purity / len(z), 4))
    return out


@torch.no_grad()
def encoder_weight_norms(model, signal_dim=12):
    """L2 norm of encoder weights on signal vs nuisance channels (noise pruning)."""
    w = torch.cat([m.weight for m in model.enc], dim=0)  # (k*l, obs_dim)
    w_sig = w[:, :signal_dim].norm().item()
    w_noi = w[:, signal_dim:].norm().item()
    n_sig, n_noi = signal_dim, w.shape[1] - signal_dim
    return dict(sig_weight_norm=round(w_sig, 4), noise_weight_norm=round(w_noi, 4),
                per_channel_weight_ratio=round((w_sig / math.sqrt(n_sig)) /
                                               max(w_noi / math.sqrt(n_noi), 1e-12), 3))


@torch.no_grad()
def action_extrap_eval(model, world, n_samples=1200):
    """1-step prediction cosine for seen actions {0,1} vs unseen {2,3}."""
    g = torch.Generator().manual_seed(888)
    s = torch.randint(0, 3, (n_samples, 4), generator=g)
    out = {}
    for aval in [0, 1, 2, 3]:
        a = torch.full((n_samples, 4), float(aval))
        z0 = model.encode(world.obs(s))
        pred = model.cell(z0, a)
        s_next = step_env(s, a)
        zt = model.encode(world.obs(s_next), target=True)
        cos = F.cosine_similarity(pred.reshape(n_samples, -1), zt.reshape(n_samples, -1), dim=-1).mean()
        out[f'cos_a{aval}'] = round(float(cos), 4)
    return out


@torch.no_grad()
def mpc_with_actions(model, world, action_vals=(0, 1), n_ep=256, h_plan=4,
                     max_env_steps=8, n_cand=512, seed=999):
    g = torch.Generator().manual_seed(seed)
    s = torch.randint(0, 3, (n_ep, 4), generator=g)
    goal = torch.randint(0, 3, (n_ep, 4), generator=g)
    while True:
        bad = (goal != s).sum(1) < 2
        if not bad.any():
            break
        goal[bad] = torch.randint(0, 3, (int(bad.sum()), 4), generator=g)
    goal_lat = model.encode(world.obs(goal), target=True)
    reached = torch.zeros(n_ep, dtype=torch.bool)
    vals = torch.tensor(action_vals, dtype=torch.float32)
    cand = vals[torch.randint(0, len(vals), (n_cand, h_plan, 4), generator=torch.Generator().manual_seed(seed + 123))]
    for _ in range(max_env_steps):
        z = model.encode(world.obs(s))
        cur = z[:, None].expand(n_ep, n_cand, model.k, model.l).reshape(n_ep * n_cand, model.k, model.l)
        ds = []
        for h in range(h_plan):
            cur = model.cell(cur, cand[:, h].repeat(n_ep, 1))
            g_rep = goal_lat[:, None].expand(n_ep, n_cand, model.k, model.l).reshape(
                n_ep * n_cand, model.k, model.l)
            ds.append(((cur - g_rep) ** 2).mean(dim=(-1, -2)))
        scale = torch.stack(ds, -1).std(dim=0).mean().clamp_min(1e-4)
        energy = torch.stack([ds[h] / scale + 0.15 * (h + 1) for h in range(h_plan)],
                             -1).min(-1).values.reshape(n_ep, n_cand)
        s = step_env(s, cand[energy.argmin(1), 0])
        reached |= (s == goal).all(1)
    return round(float(reached.float().mean()), 4)


@torch.no_grad()
def group_representation_metrics(model, world, m_per=24, target=True):
    """C_3 group-representation geometry on 81 state centroids.

    Measures (a) additivity of one-hot factor contributions on centroids (R^2),
    (b) pairwise orthogonality of the four 2D factor subspaces, (c) equilateral
    triangle geometry (120 deg pairwise angles, norm CV), (d) eigenvalues of the
    4 single-factor transition operators in the top-8 centroid subspace (moduli
    near 1 and angles at multiples of 60 deg / unit roots for cyclic permutations).
    """
    states = torch.cartesian_prod(*[torch.arange(3) for _ in range(4)])
    s_all = states[:, None, :].expand(81, m_per, 4).reshape(-1, 4)
    x_all = world.obs(s_all)
    Z = model.encode(x_all, target=target).reshape(81, m_per, -1).mean(1).numpy().astype(np.float64)
    zbar = Z.mean(0)
    X = np.zeros((81, 12))
    for j, s in enumerate(states.numpy()):
        for i in range(4):
            for k in range(3):
                X[j, i * 3 + k] = (1.0 if int(s[i]) == k else 0.0) - 1.0 / 3.0
    coef, *_ = np.linalg.lstsq(X, Z - zbar, rcond=None)
    pred = X @ coef + zbar
    r2_add = float(1 - ((Z - pred) ** 2).sum() / max(((Z - zbar) ** 2).sum(), 1e-12))
    projs, angles, ncs = [], [], []
    for i in range(4):
        Vi = np.stack([Z[states[:, i] == k].mean(0) - zbar for k in range(3)], 0)
        Vc = Vi - Vi.mean(0)
        _, _, vt = np.linalg.svd(Vc, full_matrices=False)
        b = vt[:2].T  # (D, 2) right singular vectors = subspace basis in latent space
        projs.append(b @ b.T)
        norms = np.linalg.norm(Vc, axis=1) + 1e-12
        ncs.append(float(norms.std() / norms.mean()))
        for a in range(3):
            for bb in range(a + 1, 3):
                c = float(Vc[a] @ Vc[bb] / (norms[a] * norms[bb]))
                angles.append(float(np.degrees(np.arccos(np.clip(c, -1, 1)))))
    ov = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            ov[i, j] = np.trace(projs[i] @ projs[j]) / 2.0
    off = ov[~np.eye(4, dtype=bool)]

    # Transition spectrum in top-8 centroid subspace
    _, svs, vt8 = np.linalg.svd(Z - zbar, full_matrices=False)
    B8 = vt8[:8].T
    Z8 = (Z - zbar) @ B8
    rad_list, root_angles, angle_means_per_factor = [], [], []
    for j in range(4):
        a = torch.zeros(4)
        a[j] = 1.0
        s_next = step_env(states, a.repeat(81).view(81, 4))
        sn_all = s_next[:, None, :].expand(81, m_per, 4).reshape(-1, 4)
        Zn = model.encode(world.obs(sn_all), target=target).reshape(81, m_per, -1).mean(1).numpy().astype(np.float64)
        Zn8 = (Zn - zbar) @ B8
        M, *_ = np.linalg.lstsq(Z8, Zn8, rcond=None)
        eig = np.linalg.eigvals(M)
        rad_list.extend(np.abs(eig).tolist())
        ang = np.abs(np.angle(eig, deg=True))
        nearest = np.round(ang / 60.0) * 60.0
        root_angles.extend(np.abs(ang - nearest).tolist())
        angle_means_per_factor.append(round(float(np.mean(ang)), 1))

    # Online-encoder effective rank on s_all for direct comparison across runs
    zflat = model.encode(x_all).reshape(len(s_all), -1).numpy().astype(np.float64)
    zc = zflat - zflat.mean(0)
    sv = np.linalg.svd(zc, compute_uv=False)
    p = sv / max(sv.sum(), 1e-12)
    erank = float(np.exp(-(p[p > 1e-12] * np.log(p[p > 1e-12])).sum()))
    top_svals = np.sort(svs)[::-1]
    return dict(
        g_add_r2=round(r2_add, 5),
        g_overlap=round(float(off.mean()), 4),
        g_overlap_max=round(float(off.max()), 4),
        g_angle_mean=round(float(np.mean(angles)), 2),
        g_angle_std=round(float(np.std(angles)), 2),
        g_norm_cv=round(float(np.mean(ncs)), 4),
        g_eig_mod_mean=round(float(np.mean(rad_list)), 4),
        g_eig_mod_std=round(float(np.std(rad_list)), 4),
        g_root_err_deg=round(float(np.mean(root_angles)), 2),
        g_factor_eig_angle_deg=angle_means_per_factor,
        g_sval9_over_sval8=round(float(top_svals[8] / max(top_svals[7], 1e-12)), 4),
        g_erank=round(erank, 3),
    )


# Continuous closed_loop_mpc variant matching run_fast_all.g_mpc (rel_goal_dist, tol2=0.6)
@torch.no_grad()
def g_closed_loop_mpc(model, world, n_ep=192, h_plan=4, max_env_steps=10, n_cand=384, seed=999):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(n_ep, 4, generator=g) / world.s_scale_inv
    goal = torch.randn(n_ep, 4, generator=g) / world.s_scale_inv
    d0 = torch.sqrt(((world.normalize(s) - world.normalize(goal)) ** 2).sum(-1))
    goal_lat = model.encode(world.obs(goal), target=True)
    reached = torch.zeros(n_ep, dtype=torch.bool)
    cand = torch.randint(0, 2, (n_cand, h_plan, 4), generator=torch.Generator().manual_seed(seed + 123)).float()
    tol2 = 0.6
    for _ in range(max_env_steps):
        z = model.encode(world.obs(s))
        cur = z[:, None].expand(n_ep, n_cand, model.k, model.l).reshape(n_ep * n_cand, model.k, model.l)
        ds = []
        for h in range(h_plan):
            cur = model.cell(cur, cand[:, h].repeat(n_ep, 1))
            g_rep = goal_lat[:, None].expand(n_ep, n_cand, model.k, model.l).reshape(
                n_ep * n_cand, model.k, model.l)
            ds.append(((cur - g_rep) ** 2).mean(dim=(-1, -2)))
        scale = torch.stack(ds, -1).std(dim=0).mean().clamp_min(1e-4)
        energy = torch.stack([ds[h] / scale + 0.15 * (h + 1) for h in range(h_plan)],
                             -1).min(-1).values.reshape(n_ep, n_cand)
        a = cand[energy.argmin(1), 0]
        s = s @ world.M.T + (a - 0.5) @ world.B.T + world.sigma_e * torch.randn(n_ep, 4, generator=g)
        err2 = ((world.normalize(s) - world.normalize(goal)) ** 2).sum(-1)
        reached |= err2 < tol2
    df = torch.sqrt(((world.normalize(s) - world.normalize(goal)) ** 2).sum(-1))
    return dict(plan_succ=round(float(reached.float().mean()), 4),
                rel_goal_dist=round(float((df / d0).mean()), 3))


# ---------------------------------------------------------------------------
# Nonlinear MLP encoder for group self-organization control
# ---------------------------------------------------------------------------
class MLPJEPA(nn.Module):
    """2-layer GELU MLP encoder without final LayerNorm (output reshaped to k x l)."""
    def __init__(self, obs_dim=36, hidden=128, k=4, l=4):
        super().__init__()
        self.k, self.l = k, l
        d_lat = k * l
        self.trunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.GELU(), nn.Linear(hidden, d_lat))
        self.ttrunk = nn.Sequential(nn.Linear(obs_dim, hidden), nn.GELU(), nn.Linear(hidden, d_lat))
        self.ttrunk.load_state_dict(self.trunk.state_dict())
        for p in self.ttrunk.parameters():
            p.requires_grad_(False)
        self.cell = BilinearActionCell(k, l, num_actions=4, action_bias=True)

    def encode(self, x, target=False):
        tr = self.ttrunk if target else self.trunk
        return tr(x).reshape(*x.shape[:-1], self.k, self.l)

    @torch.no_grad()
    def ema(self, decay=0.99):
        for p, tp in zip(self.trunk.parameters(), self.ttrunk.parameters()):
            tp.mul_(decay).add_(p, alpha=1 - decay)


# ---------------------------------------------------------------------------
# Checkpoint management (shared across crystal / rescue / nucleation / sustain)
# ---------------------------------------------------------------------------
C1_CONFIGS = [
    ('hard_nce', 0.1), ('hard_nce', 1.0), ('hard_nce', 3.0),
    ('sigreg', 0.003), ('sigreg', 0.01), ('sigreg', 0.1), ('sigreg', 1.0),
    ('mom2', 0.003), ('mom2', 0.03), ('mom2', 1.0),
    ('vic', 0.003), ('vic', 0.03), ('vic', 1.0),
    ('logdet', 0.003), ('logdet', 0.03), ('logdet', 1.0), ('logdet', 3.0),
    ('bare', 0.0),
]


def ckpt_path(ckpt_dir, reg, w, seed):
    return os.path.join(ckpt_dir, f'{reg}_w{w}_s{seed}.pt')


def _train_ckpt(job):
    reg, w, seed, ckpt_dir = job
    torch.set_num_threads(1)
    world, model = make_discrete_world_and_model(q_seed=991, sigma_n=3.0, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    train_steps(model, world, opt, reg, w, steps=1500, seed=seed)
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path(ckpt_dir, reg, w, seed))
    return ckpt_path(ckpt_dir, reg, w, seed)


def ensure_checkpoints(pairs, ckpt_dir, workers=4, retrain=False):
    """Ensure (reg, w, seed) checkpoints exist in ckpt_dir; train missing ones."""
    os.makedirs(ckpt_dir, exist_ok=True)
    missing = []
    for reg, w, seed in sorted(set(pairs)):
        p = ckpt_path(ckpt_dir, reg, w, seed)
        if retrain or not os.path.exists(p):
            missing.append((reg, w, seed, ckpt_dir))
    if missing:
        print(f'[ckpt] training {len(missing)} missing checkpoints...', flush=True)
        with _make_pool(workers) as pool:
            for p in pool.imap_unordered(_train_ckpt, missing):
                print('[ckpt] saved', os.path.basename(p), flush=True)


def load_model_from_ckpt(reg, w, seed, ckpt_dir):
    world, model = make_discrete_world_and_model(q_seed=991, sigma_n=3.0, seed=seed)
    model.load_state_dict(torch.load(ckpt_path(ckpt_dir, reg, w, seed), map_location='cpu', weights_only=True))
    return world, model


# ---------------------------------------------------------------------------
# Individual experiment job functions (top-level for multiprocessing)
# ---------------------------------------------------------------------------
def random_base_one(job):
    seed, steps = job
    torch.set_num_threads(1)
    world, model = make_discrete_world_and_model(q_seed=991, sigma_n=3.0, seed=seed)
    # Untrained random-init encoder + predictor baseline (0 training steps)
    m = fast_metrics(model, world, mpc_ep=128, n_cand=256)
    return dict(seed=seed, steps=0, **m)


def scan_one(job):
    reg, w, seed = job
    torch.set_num_threads(1)
    world, model = make_discrete_world_and_model(q_seed=991, sigma_n=3.0, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    t0 = time.time()
    train_steps(model, world, opt, reg, w, steps=1500, seed=seed)
    m = fast_metrics(model, world)
    return dict(reg=reg, w=w, seed=seed, **m, sec=round(time.time() - t0, 1))


def crystal_one(job):
    reg, w, seed, ckpt_dir, retrain = job
    torch.set_num_threads(1)
    if retrain or not os.path.exists(ckpt_path(ckpt_dir, reg, w, seed)):
        _train_ckpt((reg, w, seed, ckpt_dir))
    world, model = load_model_from_ckpt(reg, w, seed, ckpt_dir)
    # Common random numbers for evaluation across all models
    world.gen = torch.Generator().manual_seed(seed * 100 + 37)
    m = fast_metrics(model, world)
    cm = crystal_metrics(model, world, m_per_state=24, do_kmeans=True)
    tm = topo_on_model(model, world)
    wn = encoder_weight_norms(model)
    ax = action_extrap_eval(model, world)
    gm = group_representation_metrics(model, world, m_per=24, target=True)
    plan_bin = mpc_with_actions(model, world, action_vals=(0, 1))
    plan_ext = mpc_with_actions(model, world, action_vals=(0, 1, 2))
    row = dict(reg=reg, w=w, seed=seed, **m, **cm, **tm, **wn, **ax, **gm,
               plan_bin=plan_bin, plan_ext012=plan_ext)
    print(f"[crystal] {reg} w={w} s={seed} read={row['z_readout']:.3f} plan={row['plan_succ']:.3f} "
          f"k_topo={row['k_topo']} ari={row['km_ari']:.3f}", flush=True)
    return row


def reinit_linear(m, seed):
    g = torch.Generator().manual_seed(seed)
    fan_in = m.in_features
    w = torch.randn(m.weight.shape, generator=g) * (1.0 / (fan_in ** 0.5))
    with torch.no_grad():
        m.weight.copy_(w)


def ema_sync(model):
    with torch.no_grad():
        for m, tm in zip(model.enc, model.tenc):
            for p, tp in zip(m.parameters(), tm.parameters()):
                tp.copy_(p)


RESCUE_STARTS = [
    ('sigreg', 0.1, [0, 1, 2]), ('sigreg', 0.01, [1, 2]),
    ('mom2', 0.003, [0, 1, 2]), ('vic', 0.003, [0, 1, 2]), ('logdet', 3.0, [0, 1, 2]),
]
RESCUE_PROTOS = [
    'control_none', 'ema_sync', 'weight_noise', 'enc_reset_keepcell',
    'catalytic_nce_50', 'catalytic_nce_200', 'reg_off_detour',
]


def rescue_one(job):
    reg, w0, seed, proto, ckpt_dir = job
    torch.set_num_threads(1)
    world, model = load_model_from_ckpt(reg, w0, seed, ckpt_dir)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    torch.manual_seed(seed * 1000 + 77)
    if proto == 'control_none':
        train_steps(model, world, opt, reg, w0, steps=800, seed=seed)
    elif proto == 'ema_sync':
        ema_sync(model)
        train_steps(model, world, opt, reg, w0, steps=800, seed=seed)
    elif proto == 'weight_noise':
        with torch.no_grad():
            for m in model.enc:
                m.weight.add_(torch.randn_like(m.weight) * (0.5 * m.weight.std()))
        ema_sync(model)
        train_steps(model, world, opt, reg, w0, steps=800, seed=seed)
    elif proto == 'enc_reset_keepcell':
        for i, m in enumerate(model.enc):
            reinit_linear(m, seed * 1000 + i + 999)
        ema_sync(model)
        train_steps(model, world, opt, reg, w0, steps=800, seed=seed)
    elif proto == 'catalytic_nce_50':
        train_steps(model, world, torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4),
                    'hard_nce', 1.0, steps=50, seed=seed)
        train_steps(model, world, torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4),
                    reg, w0, steps=750, seed=seed)
    elif proto == 'catalytic_nce_200':
        train_steps(model, world, torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4),
                    'hard_nce', 1.0, steps=200, seed=seed)
        train_steps(model, world, torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4),
                    reg, w0, steps=600, seed=seed)
    elif proto == 'reg_off_detour':
        train_steps(model, world, torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4),
                    'bare', 0.0, steps=200, seed=seed)
        train_steps(model, world, torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4),
                    reg, w0, steps=600, seed=seed)
    else:
        raise ValueError(proto)
    return dict(reg=reg, w=w0, seed=seed, proto=proto, **compact_eval(model, world))


def hysteresis_one(job):
    reg, dwell, seed = job
    torch.set_num_threads(1)
    world, model = make_discrete_world_and_model(q_seed=991, sigma_n=3.0, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    grid = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
    seq = [('up', w) for w in grid] + [('down', w) for w in reversed(grid[:-1])]
    stages = []
    for idx, (branch, w) in enumerate(seq):
        train_steps(model, world, opt, reg, w, steps=dwell, seed=seed)
        do_plan = (branch == 'up' and w in (0.03, 0.3, 3.0)) or (branch == 'down' and w in (0.3, 0.03)) or idx == len(seq) - 1
        sm = compact_eval(model, world, do_plan=do_plan)
        stages.append(dict(branch=branch, w=w, **sm))
    print(f'[hyst] {reg} dwell={dwell} s={seed} done', flush=True)
    return dict(reg=reg, dwell=dwell, seed=seed, stages=stages)


def gauss_one(job):
    reg, w, seed = job
    torch.set_num_threads(1)
    world = GaussianStateWorld(q_seed=991, sigma_n=3.0, seed=seed)
    torch.manual_seed(seed)
    model = JEPAPlannerModel(world.obs_dim, k=4, l=4)
    train_steps(model, world, reg, w, steps=1500, seed=seed, world_kind='gauss')
    p = g_closed_loop_mpc(model, world)
    # linear R2 probe + invariance (matching run_fast_all.g_probe_r2)
    def sample(n, offset):
        g = torch.Generator().manual_seed(777 + offset)
        s = torch.randn(n, 4, generator=g) / world.s_scale_inv
        xs, ss = [], []
        for _ in range(10):
            xs.append(world.obs(s))
            ss.append(world.normalize(s))
            a = torch.randint(0, 2, (n, 4), generator=g).float()
            s = s @ world.M.T + (a - 0.5) @ world.B.T + world.sigma_e * torch.randn(n, 4, generator=g)
        return torch.cat(xs, 0), torch.cat(ss, 0)
    x_tr, s_tr = sample(1500, 0)
    x_te, s_te = sample(1500, 100000)
    z_tr = model.encode(x_tr).reshape(len(x_tr), -1).numpy()
    z_te = model.encode(x_te).reshape(len(x_te), -1).numpy()
    zc = z_te - z_te.mean(0, keepdims=True)
    sv = torch.linalg.svdvals(torch.tensor(zc))
    pr = sv / sv.sum()
    erank = float(torch.exp(-(pr * (pr + 1e-12).log()).sum()))
    atr = np.concatenate([z_tr, np.ones((len(z_tr), 1))], 1)
    ate = np.concatenate([z_te, np.ones((len(z_te), 1))], 1)
    reg_m = 1e-2 * np.eye(atr.shape[1]); reg_m[-1, -1] = 0.0
    w_mat = np.linalg.solve(atr.T @ atr + reg_m, atr.T @ s_tr.numpy())
    pred = ate @ w_mat
    r2 = float(1 - ((pred - s_te.numpy()) ** 2).sum() / ((s_te.numpy() - s_te.numpy().mean(0)) ** 2).sum())
    s_fix = torch.randn(512, 4, generator=torch.Generator().manual_seed(77)) / world.s_scale_inv
    cos = F.cosine_similarity(model.encode(world.obs(s_fix)).reshape(512, -1),
                              model.encode(world.obs(s_fix)).reshape(512, -1), dim=-1).mean().item()
    return dict(reg=reg, w=w, seed=seed, r2_state=round(r2, 4), erank=round(erank, 3),
                same_state_cos=round(cos, 4), **p)


NUC_REG_TARGETS = [('sigreg', 0.1), ('mom2', 0.003)]
NUC_T_SEEDS = [0, 25, 50, 75, 100, 150, 200, 300]
PERS_TARGETS = [('sigreg', 0.1), ('mom2', 0.003), ('vic', 0.003)]


def nucleation_one(job):
    reg, w0, seed, t_seed, ckpt_dir = job
    torch.set_num_threads(1)
    world, model = load_model_from_ckpt(reg, w0, seed, ckpt_dir)
    torch.manual_seed(seed * 1000 + 77)
    if t_seed > 0:
        train_steps(model, world, torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4),
                    'hard_nce', 1.0, steps=t_seed, seed=seed)
    train_steps(model, world, torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4),
                reg, w0, steps=800, seed=seed)
    row = dict(reg=reg, w=w0, seed=seed, t_seed=t_seed, **compact_eval(model, world))
    print(f"[nuc] {reg} w={w0} s={seed} t_seed={t_seed} read={row['z_readout']:.3f} plan={row['plan_succ']:.3f}", flush=True)
    return row


def persistence_one(job):
    mode, reg, w0, seed, ckpt_dir = job
    torch.set_num_threads(1)
    world, model = make_discrete_world_and_model(q_seed=991, sigma_n=3.0, seed=seed)
    if mode == 'fresh_init':
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        hist = []
        for chunk in range(8):
            train_steps(model, world, opt, reg, w0, steps=500, seed=seed)
            m = compact_eval(model, world, do_plan=True)
            hist.append(dict(step=(chunk + 1) * 500, z_readout=m['z_readout'], plan_succ=m['plan_succ'],
                             erank=m['erank'], same_state_cos=m['same_state_cos']))
    else:
        world, model = load_model_from_ckpt(reg, w0, seed, ckpt_dir)
        torch.manual_seed(seed * 1000 + 77)
        train_steps(model, world, torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4),
                    'hard_nce', 1.0, steps=200, seed=seed)
        hist = []
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        for k in range(7):
            steps = 600 if k == 0 else 500
            train_steps(model, world, opt, reg, w0, steps=steps, seed=seed)
            m = compact_eval(model, world, do_plan=True)
            step_lbl = 600 if k == 0 else 600 + k * 500
            hist.append(dict(step=step_lbl, z_readout=m['z_readout'], plan_succ=m['plan_succ'],
                             erank=m['erank'], same_state_cos=m['same_state_cos']))
    print(f'[pers] {mode} {reg} {w0} s={seed} done', flush=True)
    return dict(mode=mode, reg=reg, w=w0, seed=seed, hist=hist)


def mlp_one(job):
    reg, w, seed = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    world, _ = make_discrete_world_and_model(q_seed=991, sigma_n=3.0, seed=seed)
    model = MLPJEPA(world.obs_dim, hidden=128, k=4, l=4)
    X, A = make_trajectories(world, n_traj=512, T=14, seed=1000 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    n = X.shape[0]
    for _ in range(2000):
        b = torch.randint(0, n, (128,))
        t0 = torch.randint(0, 12, (128,))
        z0 = model.encode(X[b, t0])
        pred = model.cell(z0, A[b, t0])
        with torch.no_grad():
            target = model.encode(X[b, t0 + 1], target=True)
        loss = compute_loss(reg, w, pred, target, z0, 2e-3 * model.cell.group_lasso())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        model.ema(0.99)
    gm = group_representation_metrics(model, world, m_per=32, target=True)
    d = linear_readout_heldout(model, world, n_samples=1200)
    p = closed_loop_mpc(model, world, 'jepa', n_ep=192, n_cand=384)
    # Map to the MLP column names used in mlp_group.json for compatibility
    row = dict(reg=reg, w=w, seed=seed, z_readout=d['z_readout'], erank=d['erank'],
               add_r2=gm['g_add_r2'], subspace_overlap_mean=gm['g_overlap'],
               subspace_overlap_max=gm['g_overlap_max'], angle_mean=gm['g_angle_mean'],
               angle_std=gm['g_angle_std'], norm_cv=gm['g_norm_cv'],
               plan_succ=p['plan_succ'], plan_ham=p['plan_ham'],
               g_eig_mod_mean=gm['g_eig_mod_mean'], g_root_err_deg=gm['g_root_err_deg'])
    print(f"[mlp] {reg} w={w} s={seed} read={row['z_readout']:.3f} add_r2={row['add_r2']:.4f} "
          f"overlap={row['subspace_overlap_mean']:.4f} plan={row['plan_succ']:.3f}", flush=True)
    return row


BLIND_TARGETS = [('sigreg', 0.1), ('vic', 0.5)]
BLIND_QS = [992, 993]
BLIND_SEEDS = [5, 6, 7]
BLIND_PROTOS = ['from_scratch', 'seeded_200']


def blind_one(job):
    reg, w, q_seed, seed, proto = job
    torch.set_num_threads(1)
    world, model = make_discrete_world_and_model(q_seed=q_seed, sigma_n=3.0, seed=seed)
    X_A_seed = 5000 + seed
    hist = []
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    if proto == 'seeded_200':
        opt1 = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        train_steps(model, world, opt1, 'hard_nce', 1.0, steps=200, seed=X_A_seed)
        opt2 = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        segs = [800, 1000, 1000]
    else:
        opt2 = opt
        segs = [1000, 1000, 1000]
    done = 200 if proto == 'seeded_200' else 0
    for s_len in segs:
        train_steps(model, world, opt2, reg, w, steps=s_len, seed=X_A_seed)
        done += s_len
        d = linear_readout_heldout(model, world, n_samples=1200)
        p = closed_loop_mpc(model, world, 'jepa', n_ep=256, n_cand=512)
        hist.append(dict(step=done, z_readout=round(d['z_readout'], 4),
                         erank=d['erank'], same_state_cos=d['same_state_cos'],
                         plan_succ=p['plan_succ']))
    print(f"[blind] {reg} {w} Q={q_seed} s={seed} {proto} end=({hist[-1]['z_readout']:.3f}, {hist[-1]['plan_succ']:.3f})", flush=True)
    return dict(reg=reg, w=w, q_seed=q_seed, seed=seed, proto=proto, hist=hist)


SUSTAIN_COMBOS = (
    [('bare', 0.0)]
    + [('hard_nce', w) for w in [0.0003, 0.001, 0.003, 0.01, 0.03]]
    + [('mom2', w) for w in [0.001, 0.003, 0.01, 0.03]]
    + [('vic', w) for w in [0.001, 0.003, 0.01, 0.03]]
    + [('sigreg', w) for w in [0.001, 0.003, 0.01]]
)


def sustain_one(job):
    reg, w, seed, ckpt_dir = job
    torch.set_num_threads(1)
    world, model = load_model_from_ckpt('hard_nce', 1.0, seed, ckpt_dir)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    hist = []
    for chunk in range(3):
        train_steps(model, world, opt, reg, w, steps=1000, seed=seed)
        d = linear_readout_heldout(model, world, n_samples=800)
        with torch.no_grad():
            s = torch.randint(0, 3, (500, 4), generator=torch.Generator().manual_seed(55))
            zstd = float(model.encode(world.obs(s)).reshape(500, -1).std(0).mean())
        p = closed_loop_mpc(model, world, 'jepa', n_ep=128, n_cand=256)
        hist.append(dict(step=(chunk + 1) * 1000, z_readout=round(d['z_readout'], 4),
                         erank=d['erank'], zstd=round(zstd, 4),
                         same_state_cos=d['same_state_cos'], plan_succ=p['plan_succ']))
    print(f"[sus] {reg} {w} s={seed} read={[h['z_readout'] for h in hist]}", flush=True)
    return dict(reg=reg, w=w, seed=seed, hist=hist)


# ---------------------------------------------------------------------------
# Phase orchestration with incremental atomic-ish JSON writes
# ---------------------------------------------------------------------------
def _pool_worker_init():
    """Limit each worker to one BLAS/OpenMP thread to prevent oversubscription."""
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    torch.set_num_threads(1)


def _make_pool(workers):
    ctx_name = os.environ.get('WARP_MP_CONTEXT') or None
    return mp.get_context(ctx_name).Pool(workers, initializer=_pool_worker_init)


def _save_json(path, rows):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(rows, f, indent=2)
    os.replace(tmp, path)


def _run_pool(jobs, fn, workers, out_path, every=1):
    rows = []
    if workers <= 1:
        for j in jobs:
            rows.append(fn(j))
            if len(rows) % every == 0 or len(rows) == len(jobs):
                _save_json(out_path, rows)
    else:
        with _make_pool(workers) as pool:
            for r in pool.imap_unordered(fn, jobs):
                rows.append(r)
                if len(rows) % every == 0 or len(rows) == len(jobs):
                    _save_json(out_path, rows)
    _save_json(out_path, rows)
    print(f'[phase] wrote {len(rows)} rows -> {out_path}', flush=True)
    return rows


def run_part(name, out_dir, ckpt_dir, workers=4, retrain=False):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    t0 = time.time()
    if name == 'forces':
        out = measure_forces(num_proj=512, device_seed=42)
        _save_json(os.path.join(out_dir, 'jepa_phase_forces.json'), out)
        print('[phase] forces alphas:', {k: v['alpha'] for k, v in out.items()}, flush=True)
    elif name == 'random_base':
        jobs = [(s, 0) for s in [0, 1, 2]]
        _run_pool(jobs, random_base_one, workers, os.path.join(out_dir, 'jepa_phase_random_baseline.json'))
    elif name == 'scan':
        regs = ['sigreg', 'mom2', 'vic', 'logdet', 'hard_nce']
        ws = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
        jobs = [(r, w, s) for r in regs for w in ws for s in [0, 1, 2]]
        _run_pool(jobs, scan_one, workers, os.path.join(out_dir, 'jepa_phase_scan_lambda.json'), every=5)
    elif name == 'crystal':
        pairs = [(r, w, s) for (r, w) in C1_CONFIGS for s in [0, 1, 2]]
        ensure_checkpoints(pairs, ckpt_dir, workers=workers, retrain=retrain)
        jobs = [(r, w, s, ckpt_dir, False) for (r, w, s) in pairs]
        _run_pool(jobs, crystal_one, workers, os.path.join(out_dir, 'jepa_phase_crystal.json'), every=3)
    elif name == 'rescue':
        pairs = [(r, w, s) for (r, w, ss) in RESCUE_STARTS for s in ss]
        ensure_checkpoints(pairs, ckpt_dir, workers=workers)
        jobs = [(r, w0, s, p, ckpt_dir) for (r, w0, ss) in RESCUE_STARTS for s in ss for p in RESCUE_PROTOS]
        _run_pool(jobs, rescue_one, workers, os.path.join(out_dir, 'jepa_phase_rescue.json'), every=10)
    elif name == 'hysteresis':
        jobs = [(r, dw, s) for r in ['sigreg', 'mom2', 'vic', 'logdet', 'hard_nce']
                for dw in [200, 800] for s in [0, 1]]
        _run_pool(jobs, hysteresis_one, workers, os.path.join(out_dir, 'jepa_phase_hysteresis.json'))
    elif name == 'gauss':
        jobs = [(r, w, s) for r in ['sigreg', 'mom2', 'vic', 'logdet', 'hard_nce']
                for w in [0.01, 0.1, 0.5] for s in [0, 1, 2]]
        _run_pool(jobs, gauss_one, workers, os.path.join(out_dir, 'jepa_phase_gauss_world.json'), every=10)
    elif name == 'nucleation':
        ensure_checkpoints([(r, w0, s) for (r, w0) in NUC_REG_TARGETS for s in [0, 1, 2]], ckpt_dir, workers)
        njobs = [(r, w0, s, ts, ckpt_dir) for (r, w0) in NUC_REG_TARGETS
                 for ts in NUC_T_SEEDS for s in [0, 1, 2]]
        _run_pool(njobs, nucleation_one, workers, os.path.join(out_dir, 'jepa_phase_nucleation.json'), every=12)
        pjobs = [(mode, r, w0, s, ckpt_dir) for (r, w0) in PERS_TARGETS for s in [0, 1, 2]
                 for mode in ['nucleated', 'fresh_init']]
        _run_pool(pjobs, persistence_one, workers, os.path.join(out_dir, 'jepa_phase_persistence.json'))
    elif name == 'mlp':
        jobs = [(r, w, s) for (r, w) in [('hard_nce', 1.0), ('sigreg', 0.03), ('vic', 0.3)] for s in [0, 1, 2]]
        _run_pool(jobs, mlp_one, workers, os.path.join(out_dir, 'jepa_phase_mlp_group.json'))
    elif name == 'blind':
        jobs = [(r, w, q, s, p) for (r, w) in BLIND_TARGETS for q in BLIND_QS
                for s in BLIND_SEEDS for p in BLIND_PROTOS]
        _run_pool(jobs, blind_one, workers, os.path.join(out_dir, 'jepa_phase_blind_val.json'))
    elif name == 'sustain':
        ensure_checkpoints([('hard_nce', 1.0, s) for s in [0, 1, 2]], ckpt_dir, workers)
        jobs = [(r, w, s, ckpt_dir) for (r, w) in SUSTAIN_COMBOS for s in [0, 1, 2]]
        _run_pool(jobs, sustain_one, workers, os.path.join(out_dir, 'jepa_phase_sustain.json'), every=6)
    else:
        raise ValueError(f'Unknown part: {name}')
    print(f'[phase] part {name} finished in {round(time.time() - t0, 1)}s', flush=True)


ALL_PARTS = ['forces', 'random_base', 'crystal', 'scan', 'rescue', 'hysteresis',
             'gauss', 'nucleation', 'mlp', 'blind', 'sustain']


def main():
    ap = argparse.ArgumentParser(description='JEPA latent-phase physics experiments (v0.7)')
    ap.add_argument('--part', type=str, default='forces',
                    help="Comma-separated parts or 'all': " + ','.join(ALL_PARTS))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out-dir', type=str, default=os.path.join(ROOT, 'results'))
    ap.add_argument('--ckpt-dir', type=str, default=None,
                    help='Directory for C1 checkpoints (default: <out-dir>/phase_ckpts)')
    ap.add_argument('--retrain', action='store_true', help='Retrain crystal checkpoints even if cached')
    ap.add_argument('--mp-context', default=None, choices=['fork', 'spawn', 'forkserver'],
                    help='Multiprocessing start method (Windows defaults to spawn automatically)')
    args = ap.parse_args()
    if args.mp_context:
        os.environ['WARP_MP_CONTEXT'] = args.mp_context
    ckpt_dir = args.ckpt_dir or os.path.join(args.out_dir, 'phase_ckpts')
    parts = ALL_PARTS if args.part == 'all' else [p.strip() for p in args.part.split(',') if p.strip()]
    for p in parts:
        run_part(p, args.out_dir, ckpt_dir, workers=args.workers, retrain=args.retrain)


if __name__ == '__main__':
    main()
