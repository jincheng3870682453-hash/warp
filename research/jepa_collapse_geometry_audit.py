"""JEPA anti-collapse geometry & planning benchmark (v0.6, 2026-12-25).

Motivation
----------
Yann LeCun (2026-12-24 reply) notes that choosing the anti-collapse regularizer is
still an *open design question* for JEPA. Community audits of "solved JEPA" claims
also highlight missing JEPA-loss on/off controls and poor downstream planning.

This script tests anti-collapse regularizers under ONE controlled stress test:
  * Latent space is REDUNDANT (4 slots x 4 dims = 16 dims for 4 ternary factors,
    whose centered one-hot state manifold has intrinsic dimension 8).
  * Observations mix state one-hots with a fixed orthogonal matrix Q and append
    unpredictable i.i.d. Gaussian background channels (fresh every step).
  * Training NEVER uses state labels or pixel/observation reconstruction for the
    pure-JEPA variants. Labels are used ONLY for held-out linear-probe diagnostics
    and to simulate the true environment during closed-loop MPC evaluation.

Key evaluated criteria:
  1. Closed-loop latent-space MPC goal-reaching success rate (energy uses model
     predictions and target encoder embeddings only, never ground-truth s).
  2. Held-out linear readout z_t -> s_t (did anti-collapse preserve all factors?).
  3. Same-state cross-noise latent cosine (invariance to unpredictable noise).
  4. Latent effective rank (does regularizer fill spare dimensions with noise?).
  5. JEPA-off controls (same encoder/cell/parameters/steps, predict raw next
     observation instead of EMA target latent).

Usage:
    python research/jepa_collapse_geometry_audit.py --workers 4
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'research'))

from warp import BilinearActionCell, vicreg_loss, predictive_infonce  # noqa: E402
from warp_regularizers import sigreg_loss  # noqa: E402


class NoisyMixedWorld:
    """Deterministic controllable 4-factor ternary world + noisy mixed observations.

    s in {0,1,2}^4; binary action vector a in {0,1}^4; local rules:
      factor 0: (s + a0) % 3; factor 1: (s - a1) % 3;
      factor 2: (2s + a2) % 3; factor 3: (s + 2*a3 + 1) % 3.
    Observation x = concat(Q^T onehot(s) [12 dims], sigma_n * u [d_nuis dims]),
    where u ~ N(0, I) is drawn independently at every observation call.
    """

    def __init__(self, q_seed=991, sigma_n=3.0, d_nuis=24, seed=0):
        rng = np.random.default_rng(q_seed)
        q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
        self.Q = torch.tensor(q, dtype=torch.float32)
        self.sigma_n = sigma_n
        self.d_nuis = d_nuis if sigma_n > 0 else 0
        self.gen = torch.Generator().manual_seed(seed)
        self.obs_dim = 12 + self.d_nuis

    def obs(self, s):
        oh = F.one_hot(s, 3).float().reshape(*s.shape[:-1], 12)
        x_sig = oh @ self.Q.T
        if self.d_nuis > 0:
            noise = torch.randn(*s.shape[:-1], self.d_nuis, generator=self.gen) * self.sigma_n
            return torch.cat([x_sig, noise], dim=-1)
        return x_sig


def step_env(s, a_vec):
    nxt = torch.empty_like(s)
    for i in range(4):
        a = a_vec[..., i].long()
        si = s[..., i]
        if i == 0:
            nxt[..., i] = (si + a) % 3
        elif i == 1:
            nxt[..., i] = (si - a) % 3
        elif i == 2:
            nxt[..., i] = (2 * si + a) % 3
        else:
            nxt[..., i] = (si + 2 * a + 1) % 3
    return nxt


def make_trajectories(world, n_traj=512, T=14, seed=0):
    g = torch.Generator().manual_seed(seed)
    s = torch.randint(0, 3, (n_traj, 4), generator=g)
    xs, acts = [], []
    for _ in range(T + 4):
        xs.append(world.obs(s))
        a = torch.randint(0, 2, (n_traj, 4), generator=g).float()
        acts.append(a)
        s = step_env(s, a)
    return torch.stack(xs, 1), torch.stack(acts, 1)  # (N, T+4, D), (N, T+4, 4)


class JEPAPlannerModel(nn.Module):
    """4-slot encoder + EMA target encoder + bilinear action cell (+ JEPA-off decoder)."""

    def __init__(self, obs_dim, k=4, l=4):
        super().__init__()
        self.k, self.l = k, l
        self.enc = nn.ModuleList([nn.Linear(obs_dim, l, bias=False) for _ in range(k)])
        self.tenc = nn.ModuleList([nn.Linear(obs_dim, l, bias=False) for _ in range(k)])
        for m in self.tenc:
            for p in m.parameters():
                p.requires_grad_(False)
        self.cell = BilinearActionCell(k, l, num_actions=4, action_bias=True)
        self.dec = nn.Linear(k * l, obs_dim, bias=False)  # used ONLY in JEPA-off control

    def encode(self, x, target=False):
        ms = self.tenc if target else self.enc
        return torch.stack([m(x) for m in ms], dim=1)

    @torch.no_grad()
    def ema(self, decay=0.99):
        for m, tm in zip(self.enc, self.tenc):
            for p, tp in zip(m.parameters(), tm.parameters()):
                tp.mul_(decay).add_(p, alpha=1 - decay)


# Canonical default variants used in the main audit table.
VARIANTS = [
    'bare', 'vic_w0.1', 'vic_w0.5', 'vic_w2.0', 'sigreg_w0.05', 'sigreg_w0.5',
    'hard_nce', 'soft_nce_only', 'soft_nce_w0.2', 'soft_nce_w1.0', 'soft_nce_w5.0',
    'jepa_off_obs', 'jepa_off_obs_ms3',
]


def train_model(variant, world, seed=0, steps=2000, lr=3e-3, batch_size=128):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = JEPAPlannerModel(world.obs_dim, k=4, l=4)
    X, A = make_trajectories(world, n_traj=512, T=14, seed=1000 + seed)
    n = X.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(steps):
        b = torch.randint(0, n, (batch_size,))
        t0 = torch.randint(0, 12, (batch_size,)).clamp(max=11)
        z0 = model.encode(X[b, t0])
        zh1 = model.cell(z0, A[b, t0])
        sparse = 2e-3 * model.cell.group_lasso()

        if variant in ('jepa_off_obs', 'jepa_off_obs_ms3'):
            # JEPA-off: predict raw next observation x_{t+1} (no EMA target latents).
            x_hat1 = model.dec(zh1.reshape(batch_size, -1))
            loss_obs = F.mse_loss(x_hat1, X[b, t0 + 1])
            if variant == 'jepa_off_obs_ms3':
                cur = zh1
                ms_terms = [loss_obs]
                for k in range(1, 3):
                    cur = model.cell(cur, A[b, t0 + k])
                    ms_terms.append(F.mse_loss(model.dec(cur.reshape(batch_size, -1)), X[b, t0 + k + 1]))
                loss = torch.stack(ms_terms).mean()
            else:
                loss = loss_obs
        else:
            with torch.no_grad():
                zt1 = model.encode(X[b, t0 + 1], target=True)
            mse1 = F.mse_loss(zh1, zt1)
            if variant == 'bare':
                loss = mse1
            elif variant.startswith('vic_w'):
                w = float(variant.split('w')[1])
                loss = mse1 + w * vicreg_loss(z0) + sparse
            elif variant.startswith('sigreg_w'):
                w = float(variant.split('w')[1])
                loss = mse1 + w * sigreg_loss(z0) + sparse
            elif variant == 'hard_nce':
                loss = mse1 + 1.0 * predictive_infonce(zh1, zt1, soft=False) + sparse
            elif variant == 'soft_nce_only':
                loss = predictive_infonce(zh1, zt1, soft=True) + sparse  # zero MSE
            elif variant.startswith('soft_nce_w'):
                w = float(variant.split('w')[1])
                loss = mse1 + w * predictive_infonce(zh1, zt1, soft=True) + sparse
            else:
                raise ValueError(f'Unknown variant: {variant}')

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        model.ema(0.99)
    return model


@torch.no_grad()
def linear_readout_heldout(model, world, n_samples=2000, seed=777):
    """Fit ridge on independent train states, evaluate on disjoint held-out states."""
    def sample_states(n, s_offset):
        g = torch.Generator().manual_seed(seed + s_offset)
        s = torch.randint(0, 3, (n, 4), generator=g)
        xs, ss = [], []
        for _ in range(10):
            xs.append(world.obs(s))
            ss.append(s)
            s = step_env(s, torch.randint(0, 2, (n, 4), generator=g).float())
        return torch.cat(xs, 0), torch.cat(ss, 0)

    x_tr, s_tr = sample_states(n_samples, 0)
    x_te, s_te = sample_states(n_samples, 100000)
    z_tr = model.encode(x_tr).reshape(len(x_tr), -1).numpy()
    z_te = model.encode(x_te).reshape(len(x_te), -1).numpy()

    zc = z_te - z_te.mean(0, keepdims=True)
    sv = torch.linalg.svdvals(torch.tensor(zc))
    p = sv / sv.sum()
    erank = float(torch.exp(-(p * (p + 1e-12).log()).sum()))

    y_tr = F.one_hot(s_tr, 3).reshape(len(z_tr), -1).numpy().astype(np.float64)
    atr = np.concatenate([z_tr, np.ones((len(z_tr), 1))], 1)
    ate = np.concatenate([z_te, np.ones((len(z_te), 1))], 1)
    reg = 1e-2 * np.eye(atr.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(atr.T @ atr + reg, atr.T @ y_tr)
    pred = (ate @ w).reshape(len(z_te), 4, 3).argmax(-1)
    acc = (pred == s_te.numpy())

    # Same-state invariance across independent observation noise draws
    s_fix = torch.randint(0, 3, (512, 4), generator=torch.Generator().manual_seed(77))
    z_a = model.encode(world.obs(s_fix)).reshape(512, -1)
    z_b = model.encode(world.obs(s_fix)).reshape(512, -1)
    cos = F.cosine_similarity(z_a, z_b, dim=-1).mean().item()
    return dict(z_readout=float(acc.all(1).mean()),
                factor_acc=[round(float(v), 4) for v in acc.mean(0)],
                erank=round(erank, 3),
                same_state_cos=round(cos, 4))


@torch.no_grad()
def closed_loop_mpc(model, world, variant, n_ep=512, h_plan=4, max_env_steps=8, n_cand=1024, seed=999):
    """Goal-conditioned MPC using ONLY model predictions and target embeddings.

    Common random numbers: candidate action sequences and initial/goal states are
    identical for every variant via fixed generators. Energy is earliest-arrival:
      E = min_h [ d_h / scale + 0.15 * (h + 1) ], scale = mean std of d_h across candidates.
    """
    g = torch.Generator().manual_seed(seed)
    is_off = variant.startswith('jepa_off')
    s = torch.randint(0, 3, (n_ep, 4), generator=g)
    goal = torch.randint(0, 3, (n_ep, 4), generator=g)
    while True:
        bad = (goal != s).sum(1) < 2
        if not bad.any():
            break
        goal[bad] = torch.randint(0, 3, (int(bad.sum()), 4), generator=g)

    goal_lat = world.obs(goal) if is_off else model.encode(world.obs(goal), target=True)
    reached = torch.zeros(n_ep, dtype=torch.bool)
    cand = torch.randint(0, 2, (n_cand, h_plan, 4),
                         generator=torch.Generator().manual_seed(seed + 123)).float()

    for _ in range(max_env_steps):
        z = model.encode(world.obs(s))
        cur = z[:, None].expand(n_ep, n_cand, model.k, model.l).reshape(n_ep * n_cand, model.k, model.l)
        ds = []
        for h in range(h_plan):
            cur = model.cell(cur, cand[:, h].repeat(n_ep, 1))
            if is_off:
                fin = model.dec(cur.reshape(n_ep * n_cand, -1))
                g_rep = goal_lat[:, None, :].expand(n_ep, n_cand, -1).reshape(-1, goal_lat.shape[-1])
                d = ((fin - g_rep) ** 2).mean(dim=-1)
            else:
                g_rep = goal_lat[:, None].expand(n_ep, n_cand, model.k, model.l).reshape(
                    n_ep * n_cand, model.k, model.l)
                d = ((cur - g_rep) ** 2).mean(dim=(-1, -2))
            ds.append(d)
        stack_d = torch.stack(ds, -1)
        scale = stack_d.std(dim=0).mean().clamp_min(1e-4)
        energy = torch.stack([ds[h] / scale + 0.15 * (h + 1) for h in range(h_plan)],
                             -1).min(-1).values.reshape(n_ep, n_cand)
        s = step_env(s, cand[energy.argmin(1), 0])
        reached |= (s == goal).all(1)

    return dict(plan_succ=round(float(reached.float().mean()), 4),
                plan_ham=round(float((s != goal).float().sum(1).mean()), 3))


def run_one(job):
    variant, q_seed, sigma_n, seed, steps = job
    torch.set_num_threads(1)
    world = NoisyMixedWorld(q_seed=q_seed, sigma_n=sigma_n,
                            d_nuis=24 if sigma_n > 0 else 0, seed=seed * 100 + int(sigma_n * 10))
    t_start = time.time()
    model = train_model(variant, world, seed=seed, steps=steps)
    diag = linear_readout_heldout(model, world)
    plan = closed_loop_mpc(model, world, variant)
    row = dict(variant=variant, q_seed=q_seed, sigma_n=sigma_n, seed=seed,
               **diag, **plan, seconds=round(time.time() - t_start, 1))
    print(json.dumps({k: row[k] for k in ('variant', 'q_seed', 'sigma_n', 'seed',
                                         'z_readout', 'same_state_cos', 'plan_succ')}), flush=True)
    return row


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        groups[(r['q_seed'], r['sigma_n'], r['variant'])].append(r)
    summary = []
    for (q_seed, sigma_n, variant) in sorted(groups.keys()):
        rs = groups[(q_seed, sigma_n, variant)]
        mean = lambda key: sum(r[key] for r in rs) / len(rs)
        summary.append(dict(
            q_seed=q_seed, sigma_n=sigma_n, variant=variant, n_runs=len(rs),
            plan_succ=round(mean('plan_succ'), 4),
            plan_succ_min=round(min(r['plan_succ'] for r in rs), 4),
            plan_ham=round(mean('plan_ham'), 4),
            z_readout=round(mean('z_readout'), 4),
            z_readout_min=round(min(r['z_readout'] for r in rs), 4),
            same_state_cos=round(mean('same_state_cos'), 4),
            erank=round(mean('erank'), 3),
        ))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--q-seeds', type=int, nargs='+', default=[991, 992])
    parser.add_argument('--out', type=str, default=None)
    args = parser.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = args.out or os.path.join(root, 'results', 'jepa_collapse_geometry_audit.json')
    jobs = []
    # Noisy stress test across mixing matrices
    noisy_variants = list(VARIANTS)
    for q_seed in args.q_seeds:
        for v in noisy_variants:
            for s in args.seeds:
                jobs.append((v, q_seed, 3.0, s, args.steps))
    # Clean observation controls on Q=991
    for v in ('vic_w0.5', 'soft_nce_w1.0', 'soft_nce_only', 'jepa_off_obs'):
        for s in args.seeds:
            jobs.append((v, 991, 0.0, s, args.steps))

    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        records = pool.map(run_one, jobs)
    summary = summarize(records)
    payload = dict(config=dict(steps=args.steps, seeds=args.seeds, q_seeds=args.q_seeds,
                               l_slot=4, k_slots=4, obs_dim_clean=12, d_nuis=24,
                               total_runs=len(records), wall_seconds=round(time.time() - t0, 1)),
                   summary=summary, runs=records)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    print(f'Saved {len(records)} runs to {out_path} in {payload["config"]["wall_seconds"]}s')


if __name__ == '__main__':
    main()
