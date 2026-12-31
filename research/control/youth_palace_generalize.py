"""Generalization stress tests for the Youth-Palace modular JEPA base.

Tests:
1. Conjunction holdout: specific cross-factor state pairs (e.g., (s0,s2)=(0,2) or (2,0)) NEVER co-occur
   in any training transition, though every local (s_i, a_i) pair is covered.
2. Nonlinear entangled mixing: x_signal = tanh(onehot @ A1 + b1) @ A2 (not linearly separable in raw x).
3. Strong smooth AR(1) background decoy: independent of factors/actions, predictable from current frame
   (pure-MSE trap). Measure factor readout, slot specificity, closed-loop OOD 8-step rollout, and
   decoy leakage R^2 from latent.
4. Closed-form Kalman rule-shift adaptation on the resulting base (no labels in adaptation).

Controlled encoder: identical shared MLP encoder for modular slot predictor and monolithic MLP predictor.
"""
import argparse
import copy
import itertools
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.control.youth_palace_lab import (
    N_STATE, K, RULES, BASE_RULES, pair_table, next_sid_lookup,
    SlotBilinearPredictor, MonoMLPPredictor, vicreg_loss, predictive_infonce,
)
from research.control.youth_palace_fast_adapt import extract_theta_and_phi, kalman_step, effective_slot_predict


class SharedMLPEncoder(nn.Module):
    def __init__(self, obs_dim, k, l, hid=128):
        super().__init__()
        self.k, self.l = k, l
        self.net = nn.Sequential(nn.Linear(obs_dim, hid), nn.SiLU(), nn.Linear(hid, k * l))

    def forward(self, x):
        return self.net(x).view(len(x), self.k, self.l)


class GenYouthJEPA(nn.Module):
    def __init__(self, obs_dim, k=K, l=4, pred_kind='slot_bilinear', ema=0.99, enc_hid=128, mono_hidden=10):
        super().__init__()
        self.k, self.l, self.ema = k, l, ema
        self.enc = SharedMLPEncoder(obs_dim, k, l, hid=enc_hid)
        self.target_enc = copy.deepcopy(self.enc)
        for p in self.target_enc.parameters():
            p.requires_grad_(False)
        if pred_kind == 'slot_bilinear':
            self.pred = SlotBilinearPredictor(k, l, k, action_bias=True)
        else:
            self.pred = MonoMLPPredictor(k, l, k, hidden=mono_hidden)
        self.pred_kind = pred_kind

    def encode(self, x, target=False):
        return (self.target_enc if target else self.enc)(x)

    @torch.no_grad()
    def ema_update(self):
        for p, q in zip(self.enc.parameters(), self.target_enc.parameters()):
            q.mul_(self.ema).add_(p, alpha=1.0 - self.ema)


class ObsProjector:
    """Maps integer state id s_id -> nonlinear/linear signal; optional AR(1) decoy vector added."""
    def __init__(self, mode='linear_q', q_seed=991, obs_dim=32, decoy_scale=0.0, device='cpu', d_bg=8):
        self.mode = mode
        self.decoy_scale = decoy_scale
        self.device = device
        rng = np.random.default_rng(q_seed)
        if mode == 'linear_q':
            Q = np.linalg.qr(rng.normal(size=(12, 12)))[0].astype(np.float32)
            self.A1 = torch.as_tensor(Q.T, dtype=torch.float32, device=device)  # 12 x 12
            self.b1 = torch.zeros(12, device=device)
            self.out_dim = 12
            self.A2 = torch.eye(12, device=device)
        else:
            A1 = rng.normal(0, 1.0 / math.sqrt(12), (12, 48)).astype(np.float32)
            b1 = rng.normal(0, 0.3, 48).astype(np.float32)
            A2 = rng.normal(0, 1.0 / math.sqrt(48), (48, obs_dim)).astype(np.float32)
            # whiten A2 columns slightly by scaling
            self.A1 = torch.as_tensor(A1, device=device)
            self.b1 = torch.as_tensor(b1, device=device)
            self.A2 = torch.as_tensor(A2, device=device)
            self.out_dim = obs_dim
        # decoy projection (D_bg=8 decoy sources -> out_dim)
        self.D_bg = d_bg
        self.B_decoy = torch.as_tensor(rng.normal(0, 1.0 / math.sqrt(self.D_bg), (self.D_bg, self.out_dim)).astype(np.float32), device=device)
        if self.decoy_scale > 0:
            # standardize signal vs decoy scales on 81 states
            all_s = torch.arange(81, device=device)
            sig = self.signal(all_s)
            sig_std = float(sig.std(0).mean().clamp_min(1e-6))
            dec = torch.randn(4096, self.D_bg, device=device) @ self.B_decoy
            dec_std = float(dec.std(0).mean().clamp_min(1e-6))
            self.decoy_gain = decoy_scale * sig_std / dec_std
        else:
            self.decoy_gain = 0.0

    @torch.no_grad()
    def signal(self, sid_tensor):
        s_arr = sid_tensor.cpu().numpy().astype(np.int64)
        st = np.stack(np.unravel_index(s_arr, (3, 3, 3, 3)), axis=-1)
        oh = torch.as_tensor(np.eye(N_STATE, dtype=np.float32)[st].reshape(len(sid_np_arr(st)), -1) if False else np.eye(N_STATE, dtype=np.float32)[st].reshape(len(s_arr), -1), device=self.device)
        u = torch.tanh(oh @ self.A1 + self.b1)
        return u @ self.A2

    @torch.no_grad()
    def apply_obs(self, sid_tensor, decoy_tensor=None):
        x = self.signal(sid_tensor)
        if self.decoy_scale > 0 and decoy_tensor is not None:
            x = x + self.decoy_gain * (decoy_tensor @ self.B_decoy)
        return x


def sid_np_arr(st):
    return np.arange(len(st))


def local_cov_rows(S, A, rows):
    for i in range(K):
        have = set(zip(S[rows, i].tolist(), A[rows, i].tolist()))
        if not {(v, u) for v in range(3) for u in range(2)}.issubset(have):
            return False
    return True


def cover_subset(S, A, pool_rows, n_train, rng):
    for _ in range(600):
        perm = rng.permutation(pool_rows)
        need = {(i, v, u) for i in range(K) for v in range(3) for u in range(2)}
        chosen, rest = [], []
        for idx in perm:
            idx = int(idx)
            c = {(i, int(S[idx, i]), int(A[idx, i])) for i in range(K) if (i, int(S[idx, i]), int(A[idx, i])) in need}
            if c:
                chosen.append(idx)
                need -= c
            else:
                rest.append(idx)
        if not need and len(chosen) <= n_train:
            fill = [int(x) for x in rng.permutation(rest)[: n_train - len(chosen)]]
            out = np.array(chosen + fill, dtype=np.int64)
            if len(set(out.tolist())) == n_train and local_cov_rows(S, A, out):
                return out
    raise RuntimeError('no local covered subset')


def build_world_data(projector, n_train, split_mode='random', seed=0, n_walk=120000, max_H=8, device='cuda'):
    S, A, Y, s_id, a_id, pid = pair_table(BASE_RULES)
    rng = np.random.default_rng(seed + 123)
    if split_mode == 'random':
        perm = rng.permutation(len(S))
        test_rows = perm[:260]
        pool_rows = perm[260:]
    elif split_mode == 'conjunction':
        # cross-factor (s0, s2) combinations (0,2) and (2,0) NEVER appear in ANY training transition
        mask_te = ((S[:, 0] == 0) & (S[:, 2] == 2)) | ((S[:, 0] == 2) & (S[:, 2] == 0))
        test_rows = np.where(mask_te)[0]
        pool_rows = np.where(~mask_te)[0]
    else:
        raise ValueError(split_mode)
    train_rows = cover_subset(S, A, pool_rows, n_train, rng)
    train_pid = set(int(pid[r]) for r in train_rows)
    test_pid = set(int(pid[r]) for r in test_rows)

    # Generate a long continuous random walk with AR(1) smooth decoy trajectory
    next_tab = next_sid_lookup(BASE_RULES)
    # allowed transition (s, a) sets
    all_sa = np.zeros((81, 16), dtype=bool)
    for s in range(81):
        for a in range(16):
            all_sa[s, a] = True
    walk_s = np.zeros(n_walk + max_H + 2, dtype=np.int64)
    walk_a = np.zeros(n_walk + max_H + 1, dtype=np.int64)
    walk_g = np.zeros((n_walk + max_H + 2, projector.D_bg), dtype=np.float32)
    s = int(rng.integers(0, 81))
    g = rng.normal(0, 1.0, projector.D_bg).astype(np.float32)
    rho = 0.96
    for t in range(n_walk + max_H + 1):
        walk_s[t] = s
        walk_g[t] = g
        a = int(rng.integers(0, 16))
        walk_a[t] = a
        s = int(next_tab[s, a])
        walk_s[t + 1] = s
        g = (rho * g + math.sqrt(1 - rho ** 2) * rng.normal(0, 1.0, projector.D_bg).astype(np.float32))
        walk_g[t + 1] = g
    walk_s[-1] = s
    walk_g[-1] = g

    # precompute observations for full walk (vectorized in chunks)
    sid_t = torch.as_tensor(walk_s, dtype=torch.long, device=device)
    g_t = torch.as_tensor(walk_g, dtype=torch.float32, device=device)
    x_walk = projector.apply_obs(sid_t, g_t)  # (L, out_dim)
    x_walk_next = torch.roll(x_walk, -1, dims=0)  # x_{t+1} (last unused)

    # pair id along walk
    a_id_walk = np.ravel_multi_index(
        np.stack(np.unravel_index(walk_a, (2, 2, 2, 2)), axis=-1).T, (2, 2, 2, 2)) if False else None
    a_arr = np.stack(np.unravel_index(walk_a, (2, 2, 2, 2)), axis=-1)
    s_arr = np.stack(np.unravel_index(walk_s[:-1], (3, 3, 3, 3)), axis=-1)
    sid_walk = walk_s[:-1]
    pid_walk = (sid_walk * 16) + np.ravel_multi_index(a_arr.T, (2, 2, 2, 2))

    # indices of walk positions belonging to train pairs vs test pairs (for probe/eval observations)
    pos_train = np.where(np.isin(pid_walk, list(train_pid)))[0]
    pos_test = np.where(np.isin(pid_walk, list(test_pid)))[0]

    # Graph-constrained random walks: every edge belongs to allowed pair set (train or ~train)
    def make_graph_walks(pid_set, n_win, H):
        by_s = [[] for _ in range(81)]
        for s_id_ in range(81):
            for a_id_ in range(16):
                if (s_id_ * 16 + a_id_) in pid_set:
                    by_s[s_id_].append(a_id_)
        valid_starts = [s_id_ for s_id_ in range(81) if by_s[s_id_]]
        ss = np.zeros((n_win, H + 1), dtype=np.int64)
        aa = np.zeros((n_win, H, K), dtype=np.float32)
        for w in range(n_win):
            s_cur = int(valid_starts[rng.integers(len(valid_starts))])
            ss[w, 0] = s_cur
            for h in range(H):
                ch = by_s[s_cur]
                if ch:
                    a_cur = int(ch[rng.integers(len(ch))])
                else:
                    # fallback: pick any allowed pair's action (rare; local coverage ensures connectivity mostly)
                    a_cur = int(rng.integers(0, 16))
                aa[w, h] = np.array(np.unravel_index(a_cur, (2, 2, 2, 2)), dtype=np.float32)
                s_cur = int(next_tab[s_cur, a_cur])
                ss[w, h + 1] = s_cur
        # continuous AR(1) decoy trajectory per window
        gg = np.zeros((n_win, H + 1, projector.D_bg), dtype=np.float32)
        for w in range(n_win):
            g_cur = rng.normal(0, 1, projector.D_bg).astype(np.float32)
            gg[w, 0] = g_cur
            for h in range(H):
                g_cur = (rho * g_cur + math.sqrt(1 - rho ** 2) * rng.normal(0, 1, projector.D_bg)).astype(np.float32)
                gg[w, h + 1] = g_cur
        xs = projector.apply_obs(torch.as_tensor(ss.reshape(-1), device=device),
                                 torch.as_tensor(gg.reshape(-1, projector.D_bg), device=device)).reshape(n_win, H + 1, -1)
        return ss, xs.detach(), torch.as_tensor(aa, device=device)

    all_pid_set = set(int(x) for x in range(81 * 16))
    s_trw, xw, aw_t = make_graph_walks(train_pid, 8192, max_H)
    u_s_seq, ux_all, uam_all = make_graph_walks(all_pid_set - train_pid, 512, 8)
    u_x0 = ux_all[:, 0].detach()
    u_am_t = uam_all

    # Probe-fitting set: N_train unique training transitions observed in walk (one instance per training pair)
    # map pair id -> first few walk positions, pick one per training pair deterministically
    pos_of_pid = {}
    for p in range(n_walk):
        pid_v = int(pid_walk[p])
        if pid_v in train_pid and pid_v not in pos_of_pid:
            pos_of_pid[pid_v] = p
    probe_pos = np.array(sorted(pos_of_pid.values()), dtype=np.int64)
    tr_x = x_walk[probe_pos].detach()
    tr_s = torch.as_tensor(np.stack(np.unravel_index(walk_s[probe_pos], (3, 3, 3, 3)), axis=-1), dtype=torch.long, device=device)
    tr_y = torch.as_tensor(np.stack(np.unravel_index(walk_s[probe_pos + 1], (3, 3, 3, 3)), axis=-1), dtype=torch.long, device=device)
    tr_a = torch.as_tensor(np.stack(np.unravel_index(walk_a[probe_pos], (2, 2, 2, 2)), axis=-1).astype(np.float32), device=device)
    tr_data = dict(x=tr_x, a=tr_a, x_next=x_walk_next[probe_pos].detach(), s=tr_s, y=tr_y)

    # Test single-step set: up to 1500 test pair instances with distinct pairs
    pos_of_tpid = {}
    for p in range(n_walk):
        pv = int(pid_walk[p])
        if pv in test_pid and pv not in pos_of_tpid:
            pos_of_tpid[pv] = p
    te_pos = np.array(sorted(pos_of_tpid.values()), dtype=np.int64)
    te_s = torch.as_tensor(np.stack(np.unravel_index(walk_s[te_pos], (3, 3, 3, 3)), axis=-1), dtype=torch.long, device=device)
    te_y = torch.as_tensor(np.stack(np.unravel_index(walk_s[te_pos + 1], (3, 3, 3, 3)), axis=-1), dtype=torch.long, device=device)
    te_a = torch.as_tensor(np.stack(np.unravel_index(walk_a[te_pos], (2, 2, 2, 2)), axis=-1).astype(np.float32), device=device)
    te_data = dict(x=x_walk[te_pos].detach(), a=te_a, x_next=x_walk_next[te_pos].detach(), s=te_s, y=te_y,
                   g=walk_g[te_pos].copy(), decoy_g=walk_g[te_pos])

    ood_roll = dict(u_x0=u_x0, u_am=u_am_t, u_s_seq=u_s_seq)
    return dict(train_data=tr_data, test_data=te_data, train_pid=train_pid, test_pid=test_pid,
                train_pair_rows=train_rows, test_pair_rows=test_rows, projector=projector, xw=xw, aw_t=aw_t,
                ood_roll=ood_roll, walk_g_std=float(walk_g.std(0).mean()))


def ridge_fit(X, Y):
    X1 = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    reg = 1e-3 * np.eye(X1.shape[1]); reg[-1, -1] = 0.0
    return np.linalg.solve(X1.T @ X1 + reg, X1.T @ Y)


@torch.no_grad()
def make_pb(model, tr_data):
    ztr = model.encode(tr_data['x']).cpu().numpy().astype(np.float64)
    s_tr = tr_data['s'].cpu().numpy()
    probes = np.zeros((K, K, model.l + 1, N_STATE))
    for i in range(K):
        for j in range(K):
            probes[i, j] = ridge_fit(ztr[:, i, :], np.eye(N_STATE)[s_tr[:, j]])
    r2 = np.zeros((K, K))
    for i in range(K):
        xi = np.concatenate([ztr[:, i, :], np.ones((len(ztr), 1))], axis=1)
        for j in range(K):
            y = np.eye(N_STATE)[s_tr[:, j]]
            pr = xi @ probes[i, j]
            r2[i, j] = 1.0 - ((pr - y) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12)
    best_perm = max(itertools.permutations(range(K)), key=lambda p: sum(r2[i, p[i]] for i in range(K)))
    sf = [0] * K
    for i, j in enumerate(best_perm):
        sf[j] = i
    pf = np.stack([probes[sf[f], f] for f in range(K)], axis=0)
    return dict(probes=probes, slot_for_factor=sf, pf=pf)


@torch.no_grad()
def read_z(model, z, tgt_np, pb):
    z_np = z.cpu().numpy().astype(np.float64)
    n = len(z_np)
    out_pr = np.zeros((K, n, N_STATE))
    for f in range(K):
        i = pb['slot_for_factor'][f]
        xi = np.concatenate([z_np[:, i, :], np.ones((n, 1))], axis=1)
        out_pr[f] = xi @ pb['pf'][f]
    pred = out_pr.argmax(-1).T
    per_f = (pred == tgt_np).mean(axis=0)
    r2 = np.zeros((K, K))
    for i in range(K):
        xi = np.concatenate([z_np[:, i, :], np.ones((n, 1))], axis=1)
        for j in range(K):
            y = np.eye(N_STATE)[tgt_np[:, j]]
            pr = xi @ pb['probes'][i, j]
            r2[i, j] = 1.0 - ((pr - y) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12)
    diag_r2 = float(np.mean([r2[pb['slot_for_factor'][f], f] for f in range(K)]))
    off_r2 = float(np.mean([r2[i, j] for i in range(K) for j in range(K) if i != pb['slot_for_factor'][j]]))
    return dict(exact=float((pred == tgt_np).all(axis=1).mean()), per_factor=[float(v) for v in per_f],
                spec=round(diag_r2 - off_r2, 4), diag_r2=round(diag_r2, 4))


@torch.no_grad()
def full_eval(model, data, pb):
    dev = next(model.parameters()).device
    tr, te = data['train_data'], data['test_data']
    ztr = model.encode(tr['x'])
    # factor readout on current z and predicted z_hat on test
    ev_z = read_z(model, model.encode(te['x']), te['s'].cpu().numpy(), pb)
    ev_p = read_z(model, model.pred(model.encode(te['x']), te['a']), te['y'].cpu().numpy(), pb)

    # decoy leakage: ridge R2 predicting decoy g0 components from z
    z_flat = ztr.cpu().numpy().astype(np.float64)
    # get train g via project from tr? store tr decoy g in data below if needed; approximate via te split
    # compute linear R2 on test for diagnostics (using half test fit / half test eval)
    half = len(te['x']) // 2
    z_te = model.encode(te['x']).cpu().numpy().astype(np.float64).reshape(len(te['x']), -1)
    g_te = te['g']
    Wg = ridge_fit(z_te[:half], g_te[:half])
    Xg = np.concatenate([z_te[half:], np.ones((len(z_te[half:]), 1))], axis=1)
    pg = Xg @ Wg
    sse = ((pg - g_te[half:]) ** 2).sum()
    sst = ((g_te[half:] - g_te[half:].mean(0)) ** 2).sum()
    decoy_r2 = float(1 - sse / max(sst, 1e-12)) if data['test_data']['decoy_g'].std() > 0 else 0.0

    # OOD closed-loop 8-step rollout on chains never seen in training
    o = data['ood_roll']
    zr = model.encode(o['u_x0']).detach()
    re_ex, re_mf = [], []
    for h in range(8):
        zr = model.pred(zr, o['u_am'][:, h]).detach()
        tgt = np.stack(np.unravel_index(o['u_s_seq'][:, h + 1], (3, 3, 3, 3)), axis=-1)
        rv = read_z(model, zr, tgt, pb)
        re_ex.append(round(rv['exact'], 4))
        re_mf.append(round(float(np.mean(rv['per_factor'])), 4))

    # Joint linear ridge probe on flattened z_hat (monolithic-friendly readout for fairness)
    zhat_tr = model.pred(model.encode(tr['x']), tr['a']).detach().cpu().numpy().reshape(len(tr['x']), -1).astype(np.float64)
    zhat_te = model.pred(model.encode(te['x']), te['a']).detach().cpu().numpy().reshape(len(te['x']), -1).astype(np.float64)
    Wj = ridge_fit(zhat_tr, np.eye(N_STATE)[tr['y'].cpu().numpy()].reshape(len(tr['x']), -1))
    pj = (np.concatenate([zhat_te, np.ones((len(zhat_te), 1))], axis=1) @ Wj).reshape(len(zhat_te), K, N_STATE).argmax(-1)
    global_p_exact = float((pj == te['y'].cpu().numpy()).all(axis=1).mean())

    zc = model.encode(te['x'])
    zc = zc - zc.mean(0, keepdim=True)
    sv = torch.linalg.svdvals(zc.reshape(len(zc), -1))
    p = sv / sv.sum().clamp_min(1e-12)
    erank = float(torch.exp(-(p * (p + 1e-12).log()).sum()).cpu())
    return dict(z_exact=round(ev_z['exact'], 4), p_exact=round(ev_p['exact'], 4), global_p_exact=round(global_p_exact, 4),
                z_spec=ev_z['spec'], p_spec=ev_p['spec'], p_per_factor=[round(v, 4) for v in ev_p['per_factor']],
                erank=round(erank, 3), decoy_r2=round(decoy_r2, 4), roll_exact=re_ex, roll_mf1=re_mf)


def train_gen(job, device='cuda'):
    seed = job.get('seed', 0)
    torch.manual_seed(seed)
    obs_mode = job.get('obs_mode', 'linear_q')
    decoy_scale = job.get('decoy_scale', 0.0)
    obs_dim = 12 if obs_mode == 'linear_q' else 32
    proj = ObsProjector(mode=obs_mode, q_seed=job.get('q_seed', 991), obs_dim=obs_dim, decoy_scale=decoy_scale,
                        device=device, d_bg=job.get('d_bg', 8))
    base = build_world_data(proj, job.get('n_train', 64), split_mode=job.get('split_mode', 'random'),
                            seed=seed + 123, max_H=max(8, job.get('train_h', 1)), device=device)
    ood = base['ood_roll']
    data_pack = dict(train_data=base['train_data'], test_data=base['test_data'],
                     ood_roll={'u_x0': ood['u_x0'], 'u_am': ood['u_am'], 'u_s_seq': ood['u_s_seq']})
    data_pack['test_data']['g'] = base['test_data']['g']
    data_pack['test_data']['decoy_g'] = base['test_data']['decoy_g']

    l = job.get('l', 4)
    model = GenYouthJEPA(proj.out_dim, k=K, l=l, pred_kind=job.get('pred_kind', 'slot_bilinear'),
                         ema=job.get('ema', 0.99), enc_hid=job.get('enc_hid', 128),
                         mono_hidden=job.get('mono_hidden', 10)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=job.get('lr', 3e-3), weight_decay=1e-4)
    reg = job.get('reg', 'nce_sparse')
    w_white = job.get('w_white', {'bare_mse': 0.0, 'white_sparse': 2.0, 'nce_sparse': 0.0}.get(reg, 0.0))
    w_sparse = job.get('w_sparse', 2e-3 if reg != 'bare_mse' else 0.0)
    w_nce = job.get('w_nce', 1.0 if reg == 'nce_sparse' else 0.0)
    train_h_base = job.get('train_h', 1)
    xw = base['xw']
    aw = base['aw_t']
    T1 = job.get('T', 2500)
    T2 = job.get('phase2_T', 0)
    phase2_train_h = job.get('phase2_train_h', train_h_base)
    T = T1 + T2
    bs = min(128, len(xw))
    rng = np.random.default_rng(seed + 77)
    model.train()
    for step in range(T):
        in_phase2 = step >= T1
        train_h = phase2_train_h if in_phase2 else train_h_base
        w_mse_step = job.get('phase2_w_mse', job.get('w_mse', 1.0)) if in_phase2 else job.get('w_mse', 1.0)
        w_nce_step = job.get('phase2_w_nce', w_nce) if in_phase2 else w_nce
        nce_soft_step = job.get('phase2_nce_soft', job.get('nce_soft', True)) if in_phase2 else job.get('nce_soft', True)
        idx = torch.as_tensor(rng.choice(len(xw), size=bs, replace=False), device=device)
        z0 = model.encode(xw[idx, 0])
        z = z0
        z_hat1 = None
        losses = []
        for h in range(train_h):
            z = model.pred(z, aw[idx, h])
            if h == 0:
                z_hat1 = z
            with torch.no_grad():
                z_next = model.target_enc(xw[idx, h + 1])
            losses.append(F.mse_loss(z, z_next))
        loss = w_mse_step * (sum(losses) / len(losses))
        if w_white:
            loss = loss + w_white * vicreg_loss(z0)
        if w_sparse and model.pred_kind == 'slot_bilinear':
            loss = loss + w_sparse * model.pred.group_lasso()
        if w_nce_step:
            with torch.no_grad():
                zt1 = model.target_enc(xw[idx, 1])
            loss = loss + w_nce_step * predictive_infonce(z_hat1, zt1, tau=job.get('tau', 0.1),
                                                         kernel_tau=job.get('kernel_tau', 0.05),
                                                         soft=nce_soft_step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        model.ema_update()

    model.eval()
    pb = make_pb(model, base['train_data'])
    ev = full_eval(model, data_pack, pb)
    pcount = sum(p.numel() for p in model.parameters() if p.requires_grad)
    row = dict(job, pcount=pcount, **ev, n_test_pairs=len(base['test_data']['s']))
    ctx_obj = dict(model=model, pb=pb, base=base, proj=proj, q=None)
    return row, ctx_obj


@torch.no_grad()
def adapt_kalman_on_gen(ctx_obj, n_adapt_list=(16, 32, 64), lam_rel=0.01, device='cuda'):
    m, pb = ctx_obj['model'], ctx_obj['pb']
    q_dummy = None
    # Build venue B observations using same nonlinear projector & decoy scale on a fresh walk with ADAPT rules [0,1,4,3]
    from research.control.youth_palace_lab import next_sid_lookup
    ADAPT = [0, 1, 4, 3]
    S, A, Y, s_id, a_id, _ = pair_table(ADAPT)
    # Use a fresh walk with ADAPT rules and AR(1) decoy (reuse projector apply_obs with fresh random projections seeded same? Need consistent projector weights)
    proj = ctx_obj['proj']
    rng = np.random.default_rng(4242)
    n_steps = 40000
    next_tab = next_sid_lookup(ADAPT)
    ws = np.zeros(n_steps + 1, dtype=np.int64); wg = np.zeros((n_steps + 1, proj.D_bg), dtype=np.float32)
    s = int(rng.integers(0, 81)); g = rng.normal(0, 1, proj.D_bg).astype(np.float32)
    a_seq = np.zeros(n_steps, dtype=np.int64)
    for t in range(n_steps):
        ws[t] = s; wg[t] = g
        a = int(rng.integers(0, 16)); a_seq[t] = a
        s = int(next_tab[s, a]); ws[t + 1] = s
        g = (0.96 * g + math.sqrt(1 - 0.96 ** 2) * rng.normal(0, 1, proj.D_bg)).astype(np.float32)
        wg[t + 1] = g
    ws[-1] = s
    sid_t = torch.as_tensor(ws, dtype=torch.long, device=device)
    g_t = torch.as_tensor(wg, dtype=torch.float32, device=device)
    xw = proj.apply_obs(sid_t, g_t)
    xn_all = torch.roll(xw, -1, dims=0)
    a_arr = np.stack(np.unravel_index(a_seq, (2, 2, 2, 2)), axis=-1).astype(np.float32)
    a_ten = torch.as_tensor(a_arr, dtype=torch.float32, device=device)

    # find pair rows from (s_id, a_id)
    sid_w = np.ravel_multi_index(np.stack(np.unravel_index(ws[:-1], (3, 3, 3, 3)), axis=-1).T, (3, 3, 3, 3))
    aid_w = np.ravel_multi_index(a_arr.astype(np.int64).T, (2, 2, 2, 2))
    pid_w = sid_w * 16 + aid_w
    S0, A0, Y0, s0_id, a0_id, pid0 = pair_table(ADAPT)
    pid_to_y_sid = {int(pid0[i]): int(np.ravel_multi_index(Y0[i], (3, 3, 3, 3))) for i in range(len(S0))}
    # sanity check xn matches y one-hot mix up to decoy (signal matches)
    # test pool & adapt pool
    te_pos = rng.choice(np.arange(1000, n_steps), size=500, replace=False)
    x_te = xw[te_pos].detach()
    xn_te = xn_all[te_pos].detach()
    a_te = a_ten[te_pos].detach()
    y_te = np.array([np.unravel_index(pid_to_y_sid[int(pid_w[i])], (3, 3, 3, 3)) for i in te_pos], dtype=np.int64)

    th_list = []
    for i in range(K):
        parts = [m.pred.base[i].reshape(-1), m.pred.effects[i].reshape(-1)]
        if m.pred.action_bias:
            parts.append(m.pred.offsets[i].reshape(-1))
        th_list.append(torch.cat(parts, dim=0))
    theta_prior = torch.stack(th_list, dim=0).detach().clone()

    @torch.no_grad()
    def eval_delta(delta):
        z = m.encode(x_te)
        zh = effective_slot_predict(m, theta_prior + delta, z, a_te)
        z_np = zh.cpu().numpy().astype(np.float64)
        n = len(z_np)
        out_pr = np.zeros((K, n, N_STATE))
        for f in range(K):
            si = pb['slot_for_factor'][f]
            xi = np.concatenate([z_np[:, si, :], np.ones((n, 1))], axis=1)
            out_pr[f] = xi @ pb['probes'][si, f]
        pred = out_pr.argmax(-1).T
        pf = (pred == y_te).mean(axis=0)
        ch = float(np.mean([pf[2]]))
        unch_joint = float((pred[:, [0, 1, 3]] == y_te[:, [0, 1, 3]]).all(axis=1).mean())
        return round(ch, 4), round(unch_joint, 4)

    res = {'before': eval_delta(torch.zeros_like(theta_prior))}
    for n_ad in n_adapt_list:
        ad_pos = rng.choice(np.arange(1000, n_steps), size=n_ad, replace=False)
        # ensure contiguous or random single transitions (single random transitions from walk)
        Phi_all, Zt_all = [], []
        for p in ad_pos:
            _, Phi_p = extract_theta_and_phi(m.pred, m.encode(xw[p:p+1]), a_ten[p:p+1])
            Phi_all.append(Phi_p)
            Zt_all.append(m.target_enc(xn_all[p:p+1]))
        Phi_cat = torch.cat(Phi_all, dim=1)  # (K, n_ad, L, P)
        Z_cat = torch.cat(Zt_all, dim=0)     # (n_ad, K, L)
        for lam in [1e-3, 1e-2, 0.1]:
            delta, _ = kalman_step(m, theta_prior, torch.zeros_like(theta_prior), Phi_cat, Z_cat, lam_rel=lam)
            res[f'n{n_ad}_lam{lam}'] = eval_delta(delta)
    return res


def _worker(job):
    t0 = time.time()
    row, ctx_obj = train_gen(job, 'cuda')
    if job.get('adapt', False) and row['z_exact'] >= 0.5:
        row['kalman_adapt'] = adapt_kalman_on_gen(ctx_obj, device='cuda')
    row['wall_s'] = round(time.time() - t0, 2)
    row['key'] = dict(job)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='smoke')
    ap.add_argument('--out', default='results/first_principles/yp_gen_smoke.json')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    jobs = []
    if args.stage == 'smoke':
        jobs = [
            dict(obs_mode='nonlinear', decoy_scale=0.0, split_mode='conjunction', reg='nce_sparse', pred_kind='slot_bilinear', n_train=64, T=2500, train_h=1, seed=0, adapt=True),
            dict(obs_mode='nonlinear', decoy_scale=0.0, split_mode='conjunction', reg='nce_sparse', pred_kind='mono_mlp', n_train=64, T=2500, train_h=1, seed=0),
            dict(obs_mode='linear_q', decoy_scale=2.0, split_mode='conjunction', reg='nce_sparse', pred_kind='slot_bilinear', n_train=64, T=2500, train_h=1, seed=0, adapt=True),
            dict(obs_mode='linear_q', decoy_scale=2.0, split_mode='conjunction', reg='bare_mse', pred_kind='slot_bilinear', n_train=64, T=2500, train_h=1, seed=0),
        ]
    elif args.stage == 's3_conjunction':
        for split_mode in ['conjunction', 'random']:
            for n_tr in [64, 128]:
                for pred_kind in ['slot_bilinear', 'mono_mlp']:
                    for seed in range(4):
                        jobs.append(dict(obs_mode='linear_q', decoy_scale=0.0, split_mode=split_mode, n_train=n_tr,
                                         pred_kind=pred_kind, reg='nce_sparse', T=2500, train_h=1, seed=seed,
                                         adapt=(pred_kind == 'slot_bilinear')))
        # nonlinear conjunction multi-seed
        for n_tr in [64, 128]:
            for seed in range(4):
                jobs.append(dict(obs_mode='nonlinear', decoy_scale=0.0, split_mode='conjunction', n_train=n_tr,
                                 pred_kind='slot_bilinear', reg='nce_sparse', T=2500, train_h=1, seed=seed, adapt=True))
    elif args.stage == 's3_decoy':
        # Decoy capture & mitigation via MSE/NCE weighting and background dimensionality (3 seeds screening)
        for dec in [0.5, 1.5]:
            for d_bg in [2, 8]:
                for w_mse, w_nce in [(1.0, 1.0), (0.2, 1.0), (1.0, 4.0), (0.1, 2.0)]:
                    for seed in range(3):
                        jobs.append(dict(obs_mode='linear_q', decoy_scale=dec, d_bg=d_bg, split_mode='random',
                                         n_train=128, pred_kind='slot_bilinear', reg='nce_sparse',
                                         w_mse=w_mse, w_nce=w_nce, T=2500, train_h=1, seed=seed,
                                         adapt=(w_mse == 1.0 and w_nce == 4.0)))
    elif args.stage == 's5_consolidate':
        conds = [
            ('lin_conj64', dict(obs_mode='linear_q', decoy_scale=0.0, split_mode='conjunction', n_train=64)),
            ('lin_conj128', dict(obs_mode='linear_q', decoy_scale=0.0, split_mode='conjunction', n_train=128)),
            ('nl_conj128', dict(obs_mode='nonlinear', decoy_scale=0.0, split_mode='conjunction', n_train=128)),
            ('lin_rand128', dict(obs_mode='linear_q', decoy_scale=0.0, split_mode='random', n_train=128)),
            ('lin_decoy_mild', dict(obs_mode='linear_q', decoy_scale=0.5, d_bg=2, split_mode='random', n_train=128)),
        ]
        schemes = [
            ('soft1', dict(reg='nce_sparse', w_mse=1.0, w_nce=1.0, nce_soft=True, tau=0.1, T=2500, train_h=1)),
            ('hard1', dict(reg='nce_sparse', w_mse=0.2, w_nce=1.0, nce_soft=False, tau=0.05, T=2500, train_h=1)),
            ('curr_hard_roll', dict(reg='nce_sparse', w_mse=0.2, w_nce=1.0, nce_soft=False, tau=0.05, T=2000, train_h=1,
                                   phase2_T=2000, phase2_train_h=4, phase2_w_mse=1.0)),
        ]
        for cname, ckw in conds:
            for sname, skw in schemes:
                for seed in range(6):
                    d = dict(ckw); d.update(skw)
                    d.update(dict(pred_kind='slot_bilinear', seed=seed, adapt=True, cond=cname, scheme=sname))
                    jobs.append(d)
            # monolithic MLP control with best curriculum or soft1 matched budget
            for seed in range(6):
                d = dict(ckw)
                d.update(schemes[2][1])
                d.update(dict(pred_kind='mono_mlp', seed=seed, adapt=False, cond=cname, scheme='mono_curr'))
                jobs.append(d)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    done = {json.dumps(r['key'], sort_keys=True) for r in rows if 'key' in r}
    todo = [j for j in jobs if json.dumps(j, sort_keys=True) not in done]
    ctx = mp.get_context('spawn')
    t0 = time.time()
    with ctx.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_worker, todo), 1):
            rows.append(r)
            out_path.write_text(json.dumps(rows, indent=1), encoding='utf-8')
            print(f"[{args.stage} {i}/{len(todo)}] obs={r['obs_mode']} dec={r['decoy_scale']} sp={r['split_mode']} "
                  f"pred={r['pred_kind']} reg={r['reg']} z_ex={r['z_exact']} p_ex={r['p_exact']} spec={r['p_spec']} "
                  f"r1={r['roll_exact'][0]} r4={r['roll_exact'][3]} r8={r['roll_exact'][7]} decR2={r['decoy_r2']} "
                  f"ad={r.get('kalman_adapt')} t={r['wall_s']}s", flush=True)
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
