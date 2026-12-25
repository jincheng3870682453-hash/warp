"""Visual crystallization & contrastive-nucleation benchmark for CUDA / CPU PCs.

Extends the linearly-mixed ternary Z_3^4 phase-physics testbed (v0.7) to 32x32 RGB
observations with strong appearance nuisance and a nonlinear CNN encoder with
4 latent slots (k=4, l=8). Dynamics (step_env), EMA target encoder, action cell
(BilinearActionCell), regularizers and contrastive losses are imported from the
repository so results are directly comparable to the linear-mixing phase study.

Scientific questions this script tests:
  1. Does contrastive InfoNCE still crystallize 81 discrete states (k_topo ~ 3^m,
     ARI -> 1, orthogonal ~120-deg factor planes) when observations are pixels
     with nuisance distractors instead of linear one-hot mixtures?
  2. Can a short label-free contrastive pre-crystallization ("nucleation seed",
     same total step budget) rescue SIGReg / mom2 / bare-MSE objectives that
     otherwise lock into Gaussian noise fluid or aliased states?
  3. Does "remanence" (self-sustain after switching to bare lambda=0) and
     self-unlearning (readout peaking early then decaying) hold for CNN encoders?

Usage on RTX 4060 (8GB):
  python research/visual_phase_crystallization.py --bench --device cuda
  python research/visual_phase_crystallization.py --preset quick --device cuda --amp
  python research/visual_phase_crystallization.py --preset full --device cuda --amp

Smoke test on CPU (< 1 min):
  python research/visual_phase_crystallization.py --preset smoke --device cpu

Labels (state s) are used ONLY for generating ground-truth dynamics targets and
for offline evaluation metrics (z_readout, factor_acc, km_ari). Training loss,
k_topo/topo_width/l_topo and closed-loop MPC scoring never see state labels.
"""

import argparse
import copy
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from warp import BilinearActionCell, predictive_infonce  # noqa: E402
from warp_regularizers import sigreg_loss  # noqa: E402
from jepa_collapse_geometry_audit import step_env  # noqa: E402
from jepa_phase_physics import (  # noqa: E402
    smooth_mom2_loss, vic_hinge_loss, logdet_loss, topo_lindemann,
)

STATE_TABLE = np.array(list(itertools.product(range(3), repeat=4)), dtype=np.int64)
assert STATE_TABLE.shape == (81, 4)
S2I = {tuple(int(x) for x in row): i for i, row in enumerate(STATE_TABLE)}


def state_to_index(s):
    """s: (..., 4) long tensor or ndarray in {0,1,2} -> integer index in 0..80."""
    if isinstance(s, torch.Tensor):
        s = s.long()
        return ((s[..., 0] * 3 + s[..., 1]) * 3 + s[..., 2]) * 3 + s[..., 3]
    return ((s[..., 0] * 3 + s[..., 1]) * 3 + s[..., 2]) * 3 + s[..., 3]


def render_views(states, rng, img_size=32, noise_std=0.08, bg_jitter=0.08, n_distract=2):
    """Render N RGB images for states (N,4) with independent nuisance draws.

    Layout (non-overlapping anchors):
      factor 0: horizontal position of warm blob in top row (x = 0.18 / 0.50 / 0.82, y = 0.18)
      factor 1: hue of disc in middle-left (red / green / blue at (0.18, 0.50))
      factor 2: stripe orientation in middle-center (vertical / horizontal / diagonal)
      factor 3: ring radius in middle-right (0.035 / 0.055 / 0.075 at (0.82, 0.50))
    Nuisance: per-image background color & brightness jitter, random position jitter,
    stripe phase jitter, 2 low-contrast random-color distractor blobs, Gaussian pixel noise.
    """
    states = np.asarray(states, dtype=np.int64)
    n = len(states)
    H = W = img_size
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, H, endpoint=False) + 0.5 / H,
        np.linspace(0.0, 1.0, W, endpoint=False) + 0.5 / W,
        indexing='ij',
    )
    # Work in (N, H, W) spatial arrays and add the channel axis explicitly.
    base = rng.normal(0.22, bg_jitter, size=(n, 3, 1, 1)).astype(np.float32)
    grad = (yy - 0.5)[None, None] * rng.normal(0, 0.12, size=(n, 1, 1, 1)).astype(np.float32)
    canvas = np.broadcast_to(base + grad, (n, 3, H, W)).copy()

    # Random distractor blobs (appearance nuisance, independent of state)
    for _ in range(n_distract):
        cx = rng.uniform(0.05, 0.95, size=(n, 1, 1))
        cy = rng.uniform(0.05, 0.95, size=(n, 1, 1))
        sig = rng.uniform(0.025, 0.06, size=(n, 1, 1))
        col = rng.uniform(0.0, 1.0, size=(n, 3, 1, 1)).astype(np.float32)
        blob = np.exp(-((xx[None] - cx) ** 2 + (yy[None] - cy) ** 2) / (2 * sig ** 2))
        canvas += 0.32 * blob[:, None] * col

    # Factor 0: horizontal position of warm blob (top row)
    cx0 = (0.18 + 0.32 * states[:, 0])[:, None, None] + rng.normal(0, 0.012, (n, 1, 1))
    cy0 = 0.18 + rng.normal(0, 0.012, (n, 1, 1))
    b0 = np.exp(-((xx[None] - cx0) ** 2 + (yy[None] - cy0) ** 2) / (2 * 0.045 ** 2))
    tint0 = np.array([0.85, 0.70, 0.10], dtype=np.float32)[None, :, None, None]
    canvas += 0.65 * b0[:, None] * tint0

    # Factor 1: colored disc hue at (0.18, 0.50)
    palette = np.array([[0.95, 0.15, 0.15], [0.15, 0.85, 0.20], [0.15, 0.35, 0.95]], dtype=np.float32)
    c1x = 0.18 + rng.normal(0, 0.01, (n, 1, 1))
    c1y = 0.50 + rng.normal(0, 0.01, (n, 1, 1))
    r1 = np.sqrt((xx[None] - c1x) ** 2 + (yy[None] - c1y) ** 2)
    disc = (1.0 / (1.0 + np.exp((r1 - 0.08) * 250.0))).astype(np.float32)
    canvas += 0.60 * disc[:, None] * palette[states[:, 1]][:, :, None, None]

    # Factor 2: stripe orientation window at (0.50, 0.50)
    u = xx[None] - (0.50 + rng.normal(0, 0.01, (n, 1, 1)))
    v = yy[None] - (0.50 + rng.normal(0, 0.01, (n, 1, 1)))
    win = np.exp(-(u ** 2 + v ** 2) / (2 * 0.085 ** 2)).astype(np.float32)
    ph = rng.normal(0.0, 0.4, size=(n, 1, 1))
    pats = np.stack([np.sin(95 * u + ph), np.sin(95 * v + ph), np.sin(70 * (u + v) + ph)], axis=1)
    # pats: (N, 3, H, W) -> select one orientation per sample -> (N, 1, H, W)
    pat = np.take_along_axis(pats, np.broadcast_to(states[:, 2][:, None, None, None], (n, 1, H, W)), axis=1)
    canvas += 0.22 * win[:, None] * pat

    # Factor 3: ring radius at (0.82, 0.50)
    r_target = np.array([0.035, 0.055, 0.075], dtype=np.float32)[states[:, 3]][:, None, None]
    c3x = 0.82 + rng.normal(0, 0.008, (n, 1, 1))
    c3y = 0.50 + rng.normal(0, 0.008, (n, 1, 1))
    rr = np.sqrt((xx[None] - c3x) ** 2 + (yy[None] - c3y) ** 2)
    ring = np.exp(-((rr - r_target) ** 2) / (2 * 0.009 ** 2)).astype(np.float32)
    tint3 = np.array([0.55, 0.30, 0.90], dtype=np.float32)[None, :, None, None]
    canvas += 0.55 * ring[:, None] * tint3

    canvas += rng.normal(0.0, noise_std, size=canvas.shape).astype(np.float32)
    return np.clip(canvas, 0.0, 1.0).astype(np.float32)


class VisualTernaryWorld:
    """Pre-rendered noisy-view pools resident on `device` for fast training/eval.

    Train pool and evaluation pool use disjoint random seeds so linear readout and
    planning are evaluated on unseen appearance-noise realizations.
    """

    def __init__(self, device='cpu', n_pool=32, img_size=32, seed=1234, noise_std=0.08):
        self.device = torch.device(device)
        self.img_size = img_size
        self.n_pool = n_pool
        rng_tr = np.random.default_rng(seed)
        rng_te = np.random.default_rng(seed + 999983)
        s_tiles = np.repeat(STATE_TABLE, n_pool, axis=0)  # (81*n_pool, 4)
        imgs_tr = render_views(s_tiles, rng_tr, img_size=img_size, noise_std=noise_std)
        imgs_te = render_views(s_tiles, rng_te, img_size=img_size, noise_std=noise_std)
        self.pool_train = torch.from_numpy(imgs_tr).reshape(81, n_pool, 3, img_size, img_size).to(self.device)
        self.pool_test = torch.from_numpy(imgs_te).reshape(81, n_pool, 3, img_size, img_size).to(self.device)
        self.s_table = torch.from_numpy(STATE_TABLE).long().to(self.device)
        self.s_table_np = STATE_TABLE

    def sample_obs(self, s, target=False, generator=None):
        """s: (B,4) long tensor on self.device -> (B,3,H,W) with random pool view."""
        sid = state_to_index(s)
        views = torch.randint(0, self.n_pool, (len(sid),), device=sid.device, generator=generator)
        pool = self.pool_test if target else self.pool_train
        return pool[sid, views]

    def fixed_obs_batch(self, n_per_state=8, pool='test'):
        pool_t = self.pool_test if pool == 'test' else self.pool_train
        k = min(int(n_per_state), self.n_pool)
        xs = pool_t[:, :k].reshape(81 * k, 3, self.img_size, self.img_size)
        s = self.s_table[:, None].expand(81, k, 4).reshape(-1, 4)
        return xs, s


class ConvTrunk(nn.Module):
    def __init__(self, n_slots=4, l=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.heads = nn.ModuleList([nn.Linear(128, l) for _ in range(n_slots)])
        # LeWM-style BatchNorm1d on projected latents: prevents scale-collapse spiral
        # of unnormalized MSE JEPA (verified experimentally in CPU learnability check).
        self.bn = nn.BatchNorm1d(n_slots * l)

    def forward(self, x):
        f = self.net(x)
        z = torch.stack([h(f) for h in self.heads], dim=-1).reshape(x.shape[0], -1)
        return self.bn(z).reshape(x.shape[0], len(self.heads), -1)


class MLPActionPredictor(nn.Module):
    """Action-conditioned MLP predictor with BatchNorm output (LeWM pred_proj style)."""

    def __init__(self, n_slots=4, l=8, hidden=256):
        super().__init__()
        self.k, self.l = n_slots, l
        self.net = nn.Sequential(
            nn.Linear(n_slots * l + 4, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, n_slots * l),
        )
        self.bn = nn.BatchNorm1d(n_slots * l)

    def forward(self, z, a):
        h = self.net(torch.cat([z.reshape(z.shape[0], -1), a.reshape(a.shape[0], -1)], dim=-1))
        return self.bn(h).reshape(z.shape[0], self.k, self.l)

    def group_lasso(self):
        # Parameter-free group penalty (weight decay handled by AdamW).
        return self.bn.weight.new_tensor(0.0)


class VisualPhaseJEPA(nn.Module):
    """Nonlinear CNN 4-slot JEPA with EMA target encoder and action predictor."""

    def __init__(self, n_slots=4, l=8, predictor='mlp'):
        super().__init__()
        self.k, self.l = n_slots, l
        self.enc = ConvTrunk(n_slots, l)
        self.tenc = copy.deepcopy(self.enc)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        if predictor == 'cell':
            self.cell = BilinearActionCell(n_slots, l, num_actions=4, action_bias=True)
        elif predictor == 'mlp':
            self.cell = MLPActionPredictor(n_slots, l)
        else:
            raise ValueError(predictor)

    def encode(self, x, target=False):
        return (self.tenc if target else self.enc)(x)

    @torch.no_grad()
    def ema(self, decay=0.99):
        for po, pt in zip(self.enc.parameters(), self.tenc.parameters()):
            pt.mul_(decay).add_(po, alpha=1 - decay)


def visual_reg_loss(reg, z0):
    """Apply v0.7 regularizers on z0 of shape (B, k, l) (identical formulas)."""
    if reg == 'sigreg':
        return sigreg_loss(z0)
    if reg == 'mom2':
        return smooth_mom2_loss(z0)
    if reg == 'vic':
        return vic_hinge_loss(z0)
    if reg == 'logdet':
        return logdet_loss(z0)
    raise ValueError(f'Unknown regularizer {reg}')


def compute_visual_loss(reg, w, pred, target, z0, sparse):
    pred = pred.float()
    target = target.float().detach()
    z0 = z0.float()
    mse1 = F.mse_loss(pred, target)
    if reg == 'bare':
        return mse1 + sparse
    if reg == 'hard_nce':
        return mse1 + w * predictive_infonce(pred, target, soft=False) + sparse
    if reg == 'soft_nce':
        return mse1 + w * predictive_infonce(pred, target, soft=True) + sparse
    return mse1 + w * visual_reg_loss(reg, z0) + sparse


def train_visual(model, world, reg, w, steps, lr=1e-3, batch_size=128, ema_decay=0.99,
                 t_range=(0, 12), seed=0, device='cpu', amp=False, opt=None, track_steps=()):
    """Train in-place for `steps` steps on pre-rendered visual trajectories.

    Each batch samples fresh initial states and random binary actions on GPU,
    advances ground-truth states with step_env, and draws independent noisy views
    per frame from the train pool. Optimizer is created by caller (so protocol
    switches can explicitly reset AdamW like v0.7 nucleation experiments).
    """
    if opt is None:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    gen = torch.Generator(device='cpu').manual_seed(seed)
    max_t = t_range[1]
    # Pre-sample state trajectories & actions once on CPU (small) to avoid RNG bottlenecks
    n_traj = max(512, steps * batch_size // (max_t - t_range[0]) + 64)
    n_traj = min(n_traj, 2048)
    s0 = torch.randint(0, 3, (n_traj, 4), generator=gen)
    acts = torch.randint(0, 2, (n_traj, max_t + 4, 4), generator=gen).float()
    s_trajs = [s0]
    for t in range(max_t + 3):
        s_trajs.append(step_env(s_trajs[-1], acts[:, t]))
    S_all = torch.stack(s_trajs, dim=1).to(device)  # (N_traj, T+4, 4) long
    A_all = acts.to(device)

    track_set = set(int(s) for s in track_steps)
    history = []
    model.train()
    use_amp = bool(amp and str(device).startswith('cuda'))
    for step in range(steps):
        b = torch.randint(0, n_traj, (batch_size,), generator=gen).to(device)
        t0 = torch.randint(t_range[0], t_range[1], (batch_size,), generator=gen).to(device)
        s_cur = S_all[b, t0]
        a_cur = A_all[b, t0]
        s_nxt = S_all[b, t0 + 1]
        x_cur = world.sample_obs(s_cur)
        x_nxt = world.sample_obs(s_nxt, target=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
            z0 = model.encode(x_cur)
            pred = model.cell(z0, a_cur)
            with torch.no_grad():
                target = model.encode(x_nxt, target=True)
            sparse = 2e-3 * model.cell.group_lasso()
            loss = compute_visual_loss(reg, w, pred, target, z0, sparse)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        model.ema(ema_decay)
        if (step + 1) in track_set:
            model.eval()
            snap = quick_track(model, world, device)
            snap['step'] = step + 1
            snap['loss'] = round(float(loss.item()), 5)
            history.append(snap)
            model.train()
    return opt, history


@torch.no_grad()
def encode_flat(model, xs, target=False, device='cpu', chunk=256):
    out = []
    model.eval()
    for i in range(0, len(xs), chunk):
        xb = xs[i:i + chunk].to(device)
        out.append(model.encode(xb, target=target).float().cpu())
    return torch.cat(out).reshape(len(xs), -1)


def ridge_fit_predict(z_tr, y_tr, z_te, reg=1e-2):
    n_dim = z_tr.shape[1]
    A = np.concatenate([z_tr, np.ones((len(z_tr), 1), dtype=np.float32)], axis=1)
    B = np.concatenate([z_te, np.ones((len(z_te), 1), dtype=np.float32)], axis=1)
    R = reg * np.eye(n_dim + 1, dtype=np.float32)
    R[-1, -1] = 0.0
    W = np.linalg.solve(A.T @ A + R, A.T @ y_tr)
    return B @ W


def erank_np(z):
    zc = z - z.mean(0, keepdims=True)
    sv = np.linalg.svd(zc, compute_uv=False)
    p = sv / max(sv.sum(), 1e-12)
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def loo_state_cos(z, n_per_state):
    """Mean cosine between each view and leave-one-out mean of same-state views."""
    z3 = z.reshape(-1, n_per_state, z.shape[-1])
    mu_others = (z3.sum(1, keepdims=True) - z3) / (n_per_state - 1)
    return float(F.cosine_similarity(torch.from_numpy(z3), torch.from_numpy(mu_others), dim=-1).mean())


def slot_group_geometry(z_centroids, l=8):
    """4-factor subspace overlap & 120-deg geometry from 81 centroids.

    Aligned with jepa_phase_physics.group_representation_metrics: factor planes
    are extracted from marginal means in the FULL concatenated latent space
    (not restricted to slot f), and angle_dev_deg is the mean ABSOLUTE angle
    deviation |angle - 120| (so collinear 90/90/180 triples score ~40, not 0).

    z_centroids: (81, k, l) or (81, D) numpy array (mean latent per discrete state).
    """
    Z = np.asarray(z_centroids, dtype=np.float64).reshape(81, -1)
    zbar = Z.mean(0)
    # (a) one-hot factor additivity R^2
    X = np.zeros((81, 12))
    for j, s in enumerate(STATE_TABLE):
        for i in range(4):
            for k in range(3):
                X[j, i * 3 + k] = (1.0 if int(s[i]) == k else 0.0) - 1.0 / 3.0
    coef, *_ = np.linalg.lstsq(X, Z - zbar, rcond=None)
    pred = X @ coef + zbar
    r2_add = float(1.0 - ((Z - pred) ** 2).sum() / max(((Z - zbar) ** 2).sum(), 1e-12))

    # (b) marginal factor 2D subspaces & pairwise angles
    projs, angs, angs_dev, norms_cv = [], [], [], []
    for f in range(4):
        Vi = np.stack([Z[STATE_TABLE[:, f] == k].mean(0) - zbar for k in range(3)], 0)
        Vc = Vi - Vi.mean(0)
        _, _, vt = np.linalg.svd(Vc, full_matrices=False)
        b = vt[:2].T
        projs.append(b @ b.T)
        nrm = np.linalg.norm(Vc, axis=1)
        norms_cv.append(float(np.std(nrm) / max(np.mean(nrm), 1e-12)))
        for a in range(3):
            for bb in range(a + 1, 3):
                cos_ab = float((Vc[a] @ Vc[bb]) / max(nrm[a] * nrm[bb], 1e-12))
                ang = math.degrees(math.acos(max(-1.0, min(1.0, cos_ab))))
                angs.append(ang)
                angs_dev.append(abs(ang - 120.0))
    overlaps = []
    for i in range(4):
        for j in range(i + 1, 4):
            overlaps.append(float(np.trace(projs[i] @ projs[j]) / 2.0))
    return dict(g_add_r2=round(r2_add, 5),
                g_overlap=round(float(np.mean(overlaps)), 5),
                g_overlap_max=round(float(np.max(overlaps)), 5),
                angle_mean_deg=round(float(np.mean(angs)), 2),
                angle_dev_deg=round(float(np.mean(angs_dev)), 3),
                norm_cv=round(float(np.mean(norms_cv)), 4))


@torch.no_grad()
def quick_track(model, world, device):
    n_per = 6
    xs, _ = world.fixed_obs_batch(n_per_state=n_per, pool='test')
    zf = encode_flat(model, xs, device=device).numpy()
    ztr, _ = world.fixed_obs_batch(n_per_state=16, pool='train')
    ztr_f = encode_flat(model, ztr, device=device).numpy()
    ytr = np.repeat(np.eye(81, dtype=np.float32), len(ztr_f) // 81, axis=0)
    logits = ridge_fit_predict(ztr_f, ytr, zf)
    pred_cls = logits.reshape(81, -1, 81).argmax(-1)
    read = float((pred_cls == np.arange(81)[:, None]).mean())
    cos = loo_state_cos(zf, len(zf) // 81)
    return dict(z_readout=round(read, 4), same_state_cos=round(cos, 4))


@torch.no_grad()
def visual_mpc(model, world, n_ep=128, n_cand=256, h_plan=4, max_env_steps=8, seed=999):
    """Closed-loop latent MPC starting from noisy test-pool images of current state."""
    device = world.device
    gen = torch.Generator().manual_seed(seed)
    s = torch.randint(0, 3, (n_ep, 4), generator=gen)
    goal = torch.randint(0, 3, (n_ep, 4), generator=gen)
    while True:
        bad = (goal != s).sum(1) < 2
        if not bad.any():
            break
        goal[bad] = torch.randint(0, 3, (int(bad.sum()), 4), generator=gen)
    s_dev, goal_dev = s.to(device), goal.to(device)
    goal_imgs = world.sample_obs(goal_dev)
    goal_lat = model.encode(goal_imgs, target=False).float()  # same online encoder space as z
    reached = torch.zeros(n_ep, dtype=torch.bool, device=device)
    cand = torch.randint(0, 2, (n_cand, h_plan, 4), generator=torch.Generator().manual_seed(seed + 123)).float().to(device)
    for _ in range(max_env_steps):
        cur_imgs = world.sample_obs(s_dev)
        z = model.encode(cur_imgs).float()
        cur = z[:, None].expand(n_ep, n_cand, model.k, model.l).reshape(n_ep * n_cand, model.k, model.l)
        g_rep = goal_lat[:, None].expand(n_ep, n_cand, model.k, model.l).reshape(
            n_ep * n_cand, model.k, model.l)
        ds = []
        for h in range(h_plan):
            cur = model.cell(cur, cand[:, h].repeat(n_ep, 1))
            ds.append(((cur - g_rep) ** 2).mean(dim=(-1, -2)))
        stack_d = torch.stack(ds, -1)
        scale = stack_d.std(dim=0).mean().clamp_min(1e-4)
        energy = torch.stack([ds[h] / scale + 0.15 * (h + 1) for h in range(h_plan)], -1).min(-1).values.reshape(n_ep, n_cand)
        a0 = cand[energy.argmin(1), 0]
        s_dev = step_env(s_dev, a0)
        reached |= (s_dev == goal_dev).all(1)
    ham = float((s_dev != goal_dev).float().sum(1).mean().item())
    return dict(plan_succ=round(float(reached.float().mean().item()), 4), plan_ham=round(ham, 4))


@torch.no_grad()
def evaluate_visual_model(model, world, device='cpu', n_eval_views=8, do_plan=True, mpc_ep=128, n_cand=256):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    device = str(device)
    model.eval()
    xtr, _ = world.fixed_obs_batch(n_per_state=16, pool='train')
    xte, _ = world.fixed_obs_batch(n_per_state=n_eval_views, pool='test')
    ztr = encode_flat(model, xtr, device=device).numpy()
    zte_t = encode_flat(model, xte, device=device)
    zte = zte_t.numpy()
    ytr = np.repeat(np.eye(81, dtype=np.float32), len(ztr) // 81, axis=0)
    logits = ridge_fit_predict(ztr, ytr, zte)
    pred_cls = logits.argmax(-1)
    true_cls = np.repeat(np.arange(81), n_eval_views)
    z_readout = float((pred_cls == true_cls).mean())

    # Per-factor accuracy from a shared linear ridge to 12 one-hot factor columns
    fac_idx = np.repeat(STATE_TABLE, len(ztr) // 81, axis=0)  # (N,4)
    yfac = np.zeros((len(ztr), 12), dtype=np.float32)
    for fi in range(4):
        yfac[:, fi * 3:(fi + 1) * 3] = np.eye(3, dtype=np.float32)[fac_idx[:, fi]]
    fac_logits = ridge_fit_predict(ztr, yfac, zte).reshape(-1, 4, 3).argmax(-1)
    fac_true = np.repeat(STATE_TABLE, n_eval_views, axis=0)
    factor_acc = float((fac_logits == fac_true).mean())

    zstd = float(zte.std(0).mean())
    erank = erank_np(zte)
    z_mean = zte.reshape(81, n_eval_views, -1).mean(1)
    erank_centroid = erank_np(z_mean)
    cos = loo_state_cos(zte, n_eval_views)
    topo = topo_lindemann(zte)
    km = KMeans(n_clusters=81, n_init=10, random_state=0).fit(zte)
    ari = float(adjusted_rand_score(true_cls, km.labels_))
    purity = float(np.mean([np.bincount(true_cls[km.labels_ == c]).max() if np.any(km.labels_ == c) else 0
                           for c in range(81)]) / len(true_cls))
    kurt = float(((zte - zte.mean(0)) ** 4).mean() / max(((zte - zte.mean(0)) ** 2).mean() ** 2, 1e-12) - 3.0)
    grp = slot_group_geometry(zte_t.numpy().reshape(81, n_eval_views, model.k, model.l).mean(1), l=model.l)

    out = dict(
        z_readout=round(z_readout, 4), factor_acc=round(factor_acc, 4), zstd=round(zstd, 4),
        erank=round(erank, 3), erank_centroid=round(erank_centroid, 3),
        same_state_cos=round(cos, 4), km_ari=round(ari, 4), km_purity=round(purity, 4),
        kurt=round(kurt, 3), **topo, **grp,
    )
    if do_plan:
        out.update(visual_mpc(model, world, n_ep=mpc_ep, n_cand=n_cand))
    return out


# Preset grids: targets are (reg, w). Protocols: scratch vs seeded (contrastive warm-up).
FULL_TARGETS = [
    ('bare', 0.0),
    ('sigreg', 0.03), ('sigreg', 0.1), ('sigreg', 0.3),
    ('mom2', 0.003), ('mom2', 0.03),
    ('vic', 0.003),
    ('hard_nce', 0.1), ('soft_nce', 0.1),
]
QUICK_TARGETS = [
    ('bare', 0.0), ('sigreg', 0.1), ('mom2', 0.003), ('hard_nce', 0.1), ('soft_nce', 0.1),
]
SMOKE_TARGETS = [('sigreg', 0.1), ('hard_nce', 0.1)]
# Expanded grid includes strong contrastive weights (1.0, 3.0) that pilot showed
# drive latent erank back toward the intrinsic 8 and high same-state cosine.
EXPANDED_TARGETS = [
    ('bare', 0.0),
    ('sigreg', 0.03), ('sigreg', 0.1), ('sigreg', 0.3),
    ('mom2', 0.003), ('mom2', 0.03),
    ('vic', 0.003),
    ('hard_nce', 0.1), ('hard_nce', 1.0), ('hard_nce', 3.0),
    ('soft_nce', 0.1), ('soft_nce', 1.0),
]


def get_preset(name):
    if name == 'smoke':
        return dict(targets=SMOKE_TARGETS, protocols=['scratch', 'seeded'], seeds=[0], steps=120,
                    t_seed=40, batch_size=32, mpc_ep=32, n_cand=32)
    if name == 'quick':
        return dict(targets=QUICK_TARGETS, protocols=['scratch', 'seeded'], seeds=[0, 1], steps=3000,
                    t_seed=300, batch_size=128, mpc_ep=128, n_cand=256)
    if name == 'full':
        return dict(targets=FULL_TARGETS, protocols=['scratch', 'seeded'], seeds=[0, 1, 2], steps=3000,
                    t_seed=300, batch_size=128, mpc_ep=192, n_cand=384)
    if name == 'expanded':
        return dict(targets=EXPANDED_TARGETS, protocols=['scratch', 'seeded'], seeds=[0, 1, 2], steps=3000,
                    t_seed=300, batch_size=128, mpc_ep=128, n_cand=256)
    raise ValueError(name)


def _load_ckpt_row(save_ckpt_dir, tag, steps, batch_size):
    if not save_ckpt_dir:
        return None
    p = Path(save_ckpt_dir) / f'{tag}.pt'
    if not p.exists():
        return None
    try:
        ckpt = torch.load(str(p), map_location='cpu', weights_only=False)
        row = ckpt.get('row')
        if row and row.get('steps') == steps and row.get('batch_size') == batch_size:
            return row
    except Exception:
        return None
    return None


def _save_ckpt_atomic(path, obj):
    tmp = path.with_suffix('.pt.tmp')
    torch.save(obj, str(tmp))
    os.replace(str(tmp), str(path))


def run_one(job, world, device, amp=False, lr=1e-3, save_ckpt_dir=None, resume_rows=None):
    reg, w, proto, seed, steps, t_seed, batch_size, mpc_ep, n_cand = job
    tag = f'{reg}_w{w}_{proto}_s{seed}'
    if resume_rows and tag in resume_rows:
        return None
    cached = _load_ckpt_row(save_ckpt_dir, tag, steps, batch_size)
    if cached is not None:
        print(f'[{tag}] recovered from checkpoint (skip training)', flush=True)
        return cached
    torch.manual_seed(seed * 100 + 11)
    if str(device).startswith('cuda'):
        torch.cuda.manual_seed_all(seed * 100 + 11)
    model = VisualPhaseJEPA(n_slots=4, l=8).to(device)
    total = steps
    track_pts = sorted(set(max(1, int(total * f)) for f in (0.17, 0.33, 0.67, 1.0)))
    t0 = time.time()
    hist = []
    if proto == 'scratch' or t_seed == 0:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        _, hist = train_visual(model, world, reg, w, total, lr=lr, batch_size=batch_size,
                               seed=seed * 1000 + 5, device=device, amp=amp, opt=opt, track_steps=track_pts)
    elif proto == 'seeded':
        # Equal total budget: t_seed contrastive nucleation + (total - t_seed) target steps,
        # fresh AdamW on objective switch (matching v0.7 nucleation_one convention).
        opt_seed = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        _, hist0 = train_visual(model, world, 'hard_nce', 1.0, t_seed, lr=lr, batch_size=batch_size,
                                seed=seed * 1000 + 5, device=device, amp=amp, opt=opt_seed,
                                track_steps=[t_seed])
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        _, hist1 = train_visual(model, world, reg, w, total - t_seed, lr=lr, batch_size=batch_size,
                                seed=seed * 1000 + 5 + 77, device=device, amp=amp, opt=opt,
                                track_steps=[max(1, int((total - t_seed) * f)) for f in (0.33, 0.67, 1.0)])
        hist = hist0 + hist1
    else:
        raise ValueError(proto)

    metrics = evaluate_visual_model(model, world, device=device, do_plan=True,
                                    mpc_ep=mpc_ep, n_cand=n_cand)
    elapsed = round(time.time() - t0, 2)
    row = dict(tag=tag, reg=reg, w=w, proto=proto, seed=seed, steps=total,
               t_seed=t_seed if proto == 'seeded' else 0, batch_size=batch_size,
               elapsed_s=elapsed, track=hist, **metrics)
    if save_ckpt_dir:
        Path(save_ckpt_dir).mkdir(parents=True, exist_ok=True)
        _save_ckpt_atomic(Path(save_ckpt_dir) / f'{tag}.pt',
                          {'state_dict': model.state_dict(), 'predictor': type(model.cell).__name__, 'row': row})
    print(f"[{tag}] read={row['z_readout']:.3f} plan={row.get('plan_succ', float('nan')):.3f} "
          f"erank={row['erank']:.2f} cos={row['same_state_cos']:.3f} "
          f"kt={row['k_topo']} tw={row['topo_width']:.2f} ari={row['km_ari']:.3f} "
          f"ov={row['g_overlap']:.4f} adev={row['angle_dev_deg']:.1f} ({elapsed}s)", flush=True)
    return row


def run_benchmark(device='cuda', amp=True, n_steps=100, batch_size=128):
    device_obj = torch.device(device)
    if device_obj.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but torch.cuda.is_available() is False')
    torch.manual_seed(0)
    world = VisualTernaryWorld(device=device_obj, n_pool=32)
    model = VisualPhaseJEPA(n_slots=4, l=8).to(device_obj)
    if device_obj.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device_obj)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    # Warmup 10 steps (cuDNN autotune / kernel init)
    train_visual(model, world, 'sigreg', 0.1, 10, batch_size=batch_size, device=device_obj,
                 amp=amp, opt=opt)
    if device_obj.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.time()
    train_visual(model, world, 'sigreg', 0.1, n_steps, batch_size=batch_size, device=device_obj,
                 amp=amp, opt=opt)
    if device_obj.type == 'cuda':
        torch.cuda.synchronize()
    dt = (time.time() - t0) / n_steps
    t_eval = time.time()
    ev = evaluate_visual_model(model, world, device=str(device_obj), do_plan=True)
    eval_s = time.time() - t_eval
    peak_mb = float(torch.cuda.max_memory_allocated(device_obj) / 1e6) if device_obj.type == 'cuda' else 0.0
    gpu_name = torch.cuda.get_device_name(device_obj) if device_obj.type == 'cuda' else 'CPU'
    quick_n = len(QUICK_TARGETS) * 2 * 2
    full_n = len(FULL_TARGETS) * 2 * 3
    quick_s = quick_n * (3000 * dt + eval_s + 1.0)
    full_s = full_n * (3000 * dt + eval_s + 1.0)
    out = dict(
        device=str(device_obj), gpu_name=gpu_name, amp=bool(amp and device_obj.type == 'cuda'),
        batch_size=batch_size, ms_per_step=round(dt * 1000, 3), eval_s=round(eval_s, 3),
        peak_vram_mb=round(peak_mb, 1),
        est_quick_minutes=round(quick_s / 60, 1), est_full_minutes=round(full_s / 60, 1),
        sample_metrics=ev,
    )
    print(json.dumps(out, indent=2), flush=True)
    return out


_WORKER_WORLD = None


def _enable_cuda_fastmath(device):
    if str(device).startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def _worker_init(device):
    import torch as _t
    _t.set_num_threads(1)
    _enable_cuda_fastmath(device)
    global _WORKER_WORLD
    _WORKER_WORLD = VisualTernaryWorld(device=device, n_pool=32)


def _worker_run(task):
    job, device, amp, lr, save_ckpt_dir = task
    return run_one(job, _WORKER_WORLD, device, amp=amp, lr=lr, save_ckpt_dir=save_ckpt_dir)


def _write_json_atomic(path, rows):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    os.replace(str(tmp), str(path))


def job_tag(j):
    return f'{j[0]}_w{j[1]}_{j[2]}_s{j[3]}'


def main():
    ap = argparse.ArgumentParser(description='Visual JEPA crystallization & nucleation (4060-ready)')
    ap.add_argument('--preset', default='quick', choices=['smoke', 'quick', 'full', 'expanded'])
    ap.add_argument('--workers', type=int, default=1, help='Parallel processes on device (e.g. 4 on 4060)')
    ap.add_argument('--device', default='auto', help='auto | cuda | cpu')
    ap.add_argument('--amp', action='store_true', help='Enable bf16 autocast on CUDA')
    ap.add_argument('--batch-size', type=int, default=None)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--t-seed', type=int, default=None)
    ap.add_argument('--seeds', type=int, nargs='+', default=None)
    ap.add_argument('--targets', default=None, help='Optional filter like sigreg:0.1,hard_nce:0.1')
    ap.add_argument('--out-dir', default=str(ROOT / 'results' / 'visual_phase'))
    ap.add_argument('--bench', action='store_true', help='Benchmark this machine and estimate runtimes')
    ap.add_argument('--run-after-bench', action='store_true', help='Continue running --preset after --bench')
    ap.add_argument('--resume', action='store_true', help='Skip tags already present in output JSON')
    args = ap.parse_args()

    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit('CUDA not available. Re-run with --device cpu or install CUDA PyTorch.')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.bench:
        bench = run_benchmark(device=device, amp=args.amp or device.startswith('cuda'))
        (out_dir / 'visual_phase_bench.json').write_text(json.dumps(bench, indent=2), encoding='utf-8')
        if not args.run_after_bench:
            return

    cfg = get_preset(args.preset)
    if args.batch_size is not None:
        cfg['batch_size'] = args.batch_size
    if args.steps is not None:
        cfg['steps'] = args.steps
    if args.t_seed is not None:
        cfg['t_seed'] = args.t_seed
    if args.seeds is not None:
        cfg['seeds'] = args.seeds
    targets = cfg['targets']
    if args.targets:
        wanted = set()
        for item in args.targets.split(','):
            r, w = item.split(':')
            wanted.add((r, float(w)))
        targets = [(r, w) for (r, w) in targets if (r, w) in wanted]

    _enable_cuda_fastmath(device)
    json_name = f'visual_phase_{args.preset}_{device}.json'
    json_path = out_dir / json_name
    resume_rows = {}
    if args.resume and json_path.exists():
        try:
            resume_rows = {r['tag']: r for r in json.loads(json_path.read_text(encoding='utf-8'))}
        except Exception:
            resume_rows = {}
    by_tag = dict(resume_rows)
    ckpt_dir = str(out_dir / 'ckpts')
    if args.resume and Path(ckpt_dir).is_dir():
        # Recover completed runs directly from atomic checkpoints if JSON was lost/corrupted.
        for p in Path(ckpt_dir).glob('*.pt'):
            row = _load_ckpt_row(ckpt_dir, p.stem, cfg['steps'], cfg['batch_size'])
            if row is not None and row['tag'] not in by_tag:
                by_tag[row['tag']] = row
        if by_tag:
            _write_json_atomic(json_path, list(by_tag.values()))

    jobs = [(r, w, proto, s, cfg['steps'], cfg['t_seed'], cfg['batch_size'], cfg['mpc_ep'], cfg['n_cand'])
            for (r, w) in targets for proto in cfg['protocols'] for s in cfg['seeds']]
    pending_jobs = [j for j in jobs
                    if f'{j[0]}_w{j[1]}_{j[2]}_s{j[3]}' not in by_tag]
    t_all = time.time()

    def ordered_rows():
        return [by_tag[job_tag(j)] for j in jobs
                if job_tag(j) in by_tag]

    if args.workers and args.workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context('spawn')
        tasks = [(j, device, args.amp, args.lr, ckpt_dir) for j in pending_jobs]
        with ctx.Pool(args.workers, initializer=_worker_init, initargs=(device,)) as pool:
            for i, row in enumerate(pool.imap_unordered(_worker_run, tasks), 1):
                by_tag[row['tag']] = row
                _write_json_atomic(json_path, ordered_rows())
                print(f'Progress {i}/{len(pending_jobs)} new jobs ({time.time() - t_all:.0f}s)', flush=True)
    else:
        world = VisualTernaryWorld(device=device, n_pool=32)
        for i, j in enumerate(pending_jobs, 1):
            row = run_one(j, world, device, amp=args.amp, lr=args.lr, save_ckpt_dir=ckpt_dir)
            by_tag[row['tag']] = row
            _write_json_atomic(json_path, ordered_rows())
            print(f'Progress {i}/{len(pending_jobs)} new jobs ({time.time() - t_all:.0f}s)', flush=True)
    _write_json_atomic(json_path, ordered_rows())
    print(f'Finished {len(jobs)} jobs ({len(pending_jobs)} new) in {round((time.time() - t_all) / 60, 2)} min -> {json_path}', flush=True)


if __name__ == '__main__':
    main()
