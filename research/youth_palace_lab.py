"""Youth-palace mechanism lab (v2): modular slot discovery, multi-step latent imagination, local rule adaptation.

Strict rules:
- Zero state labels and zero observation-reconstruction CE in training or adaptation.
- Actions a in {0,1}^K are proprioceptive motor commands (buttons WE pressed), never expert policy labels.
- Inputs are orthogonally mixed one-hot states x = flatten(one_hot(s)) @ Q.T (+ optional background decoy).
- Metrics use a FIXED slot->factor assignment determined ONLY on training split and independent per-slot
  ridge probes (never joint ridge across concatenated slots; never pick assignment on test labels).
- Mental rollout encodes x_0 ONCE and rolls predictor in latent space; every transition in test rollout
  chains belongs to pairs NEVER seen in training (strict held-out composition chains).

Run:
  PYTHONPATH=research python research/youth_palace_lab.py --stage s1 --workers 4 --out results/first_principles/yp_s1.json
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

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('JEPA_CACHE_DIR', str(REPO / '.cache'))

N_STATE = 3
K = 4
RULES = [
    lambda s, a: (s + a) % 3,          # 0: increment
    lambda s, a: (s - a) % 3,          # 1: decrement
    lambda s, a: (2 * s + a) % 3,      # 2: reflect(0->0,1->2,2->1) + action
    lambda s, a: (s + 2 * a + 1) % 3,  # 3: increment + shift
    lambda s, a: (2 - s + a) % 3,      # 4: reflect + action (different from 2)
    lambda s, a: (2 * s + 1 - a) % 3,  # 5: double + 1 - action
]
BASE_RULES = [0, 1, 2, 3]
ADAPT_RULES = [0, 1, 4, 3]


# ------------------------- World & Transitions -------------------------

def pair_table(rules):
    states = np.array(np.meshgrid(*[np.arange(N_STATE)] * K, indexing='ij')).reshape(K, -1).T  # (81,4)
    acts = np.array(np.meshgrid(*[np.arange(2)] * K, indexing='ij')).reshape(K, -1).T          # (16,4)
    S = np.repeat(states, len(acts), axis=0)
    A = np.tile(acts, (len(states), 1))
    Y = np.zeros_like(S)
    for i in range(K):
        Y[:, i] = RULES[rules[i]](S[:, i], A[:, i])
    # flat integer pair id = state_id * 16 + action_id
    s_id = np.ravel_multi_index(S.T, (3, 3, 3, 3))
    a_id = np.ravel_multi_index(A.T, (2, 2, 2, 2))
    pid = s_id * 16 + a_id
    return S, A, Y, s_id, a_id, pid


PID_TO_ROW = {}
_S, _A, _, _s_id, _a_id, _pid = pair_table(BASE_RULES)
for _r, _p in enumerate(_pid.tolist()):
    PID_TO_ROW[_p] = _r

NEXT_LOOKUP = {}  # (s_id, a_id) -> y_s_id
for _s in range(81):
    _st = np.array(np.unravel_index(_s, (3, 3, 3, 3)))
    for _a in range(16):
        _at = np.array(np.unravel_index(_a, (2, 2, 2, 2)))
        _y = np.array([RULES[BASE_RULES[i]](int(_st[i]), int(_at[i])) for i in range(K)])
        NEXT_LOOKUP[(_s, _a)] = int(np.ravel_multi_index(_y, (3, 3, 3, 3)))


def next_sid_lookup(rules):
    tab = np.zeros((81, 16), dtype=np.int64)
    for s in range(81):
        st = np.array(np.unravel_index(s, (3, 3, 3, 3)))
        for a in range(16):
            at = np.array(np.unravel_index(a, (2, 2, 2, 2)))
            y = np.array([RULES[rules[i]](int(st[i]), int(at[i])) for i in range(K)])
            tab[s, a] = int(np.ravel_multi_index(y, (3, 3, 3, 3)))
    return tab


def local_coverage_rows(S, A, rows):
    for i in range(K):
        have = set(zip(S[rows, i].tolist(), A[rows, i].tolist()))
        need = {(v, u) for v in range(N_STATE) for u in range(2)}
        if not need.issubset(have):
            return False
    return True


def greedy_cover_rows(S, A, pool_rows, n_train, rng):
    for _ in range(400):
        perm = rng.permutation(pool_rows)
        need = {(i, v, u) for i in range(K) for v in range(N_STATE) for u in range(2)}
        chosen, rest = [], []
        for idx in perm:
            idx = int(idx)
            contrib = {(i, int(S[idx, i]), int(A[idx, i])) for i in range(K)
                       if (i, int(S[idx, i]), int(A[idx, i])) in need}
            if contrib:
                chosen.append(idx)
                need -= contrib
            else:
                rest.append(idx)
        if not need and len(chosen) <= n_train:
            fill = [int(x) for x in rng.permutation(rest)[: n_train - len(chosen)]]
            out = np.array(chosen + fill, dtype=np.int64)
            if len(set(out.tolist())) == n_train and local_coverage_rows(S, A, out):
                return out
    return None


def make_q(seed):
    rng = np.random.default_rng(seed)
    return np.linalg.qr(rng.normal(size=(K * N_STATE, K * N_STATE)))[0].astype(np.float32)


def obs_from_sid(sid_np, q):
    s_arr = np.stack(np.unravel_index(sid_np, (3, 3, 3, 3)), axis=-1).astype(np.int64)
    oh = np.eye(N_STATE, dtype=np.float32)[s_arr].reshape(len(sid_np), -1)
    return (oh @ q.T).astype(np.float32)


def build_splits(n_train, q_seed, split_seed):
    S, A, Y, s_id, a_id, pid = pair_table(BASE_RULES)
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(S))
    test_rows = perm[:260]
    pool_rows = perm[260:]
    train_rows = greedy_cover_rows(S, A, pool_rows, n_train, rng)
    if train_rows is None:
        raise RuntimeError(f'no local-covered train split of size {n_train}')
    train_pid = set(int(pid[r]) for r in train_rows)
    q = make_q(q_seed)
    train_data = dict(x=obs_from_sid(s_id[train_rows], q), a=A[train_rows].astype(np.float32),
                      s=S[train_rows].astype(np.int64), y=Y[train_rows].astype(np.int64))
    test_data = dict(x=obs_from_sid(s_id[test_rows], q), a=A[test_rows].astype(np.float32),
                     x_next=obs_from_sid(np.array([np.ravel_multi_index(Y[r], (3, 3, 3, 3)) for r in test_rows]), q),
                     s=S[test_rows].astype(np.int64), y=Y[test_rows].astype(np.int64))
    return q, train_rows, train_pid, train_data, test_data


def build_walk_windows(train_pid, n_windows, max_H, seed, only_unseen=False):
    """Random-walk windows whose every transition is in train_pid (or NOT in train_pid if only_unseen)."""
    rng = np.random.default_rng(seed)
    next_tab = next_sid_lookup(BASE_RULES)
    # allowed (s_id, a_id) pairs
    allowed = []
    for s in range(81):
        for a in range(16):
            in_tr = (s * 16 + a) in train_pid
            if (in_tr and not only_unseen) or ((not in_tr) and only_unseen):
                allowed.append((s, a))
    allowed = np.array(allowed, dtype=np.int64)
    # map s -> allowed actions list
    by_s = [[] for _ in range(81)]
    for s, a in allowed.tolist():
        by_s[s].append(a)
    valid_starts = [s for s in range(81) if by_s[s]]

    s_seq = np.zeros((n_windows, max_H + 1), dtype=np.int64)
    a_seq = np.zeros((n_windows, max_H), dtype=np.int64)
    for w in range(n_windows):
        s = int(rng.choice(valid_starts))
        s_seq[w, 0] = s
        for h in range(max_H):
            choices = by_s[s]
            if not choices:  # dead end under strict mask: fallback to any allowed (keeps window valid except chain continuity)
                a = int(allowed[rng.integers(len(allowed))][1])
            else:
                a = int(choices[rng.integers(len(choices))])
            a_seq[w, h] = a
            s = int(next_tab[s, a])
            s_seq[w, h + 1] = s
    a_mat = np.stack([np.stack(np.unravel_index(a_seq[:, h], (2, 2, 2, 2)), axis=-1) for h in range(max_H)], axis=1).astype(np.float32)
    return s_seq, a_seq, a_mat


# ------------------------- Models -------------------------

class SlotLinearEncoder(nn.Module):
    def __init__(self, k, obs_dim, l):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(k, obs_dim, l) * (1.0 / math.sqrt(obs_dim)))
        self.bias = nn.Parameter(torch.zeros(k, l))
        self.k, self.l = k, l

    def forward(self, x):
        return torch.einsum('bd,kdl->bkl', x, self.weight) + self.bias


class SlotBilinearPredictor(nn.Module):
    def __init__(self, k, l, num_actions, action_bias=True):
        super().__init__()
        self.k, self.l, self.num_actions = k, l, num_actions
        self.base = nn.Parameter(torch.eye(l).repeat(k, 1, 1))
        self.effects = nn.Parameter(torch.zeros(k, num_actions, l, l))
        self.action_bias = action_bias
        if action_bias:
            self.offsets = nn.Parameter(torch.zeros(k, num_actions, l))

    def forward(self, z, a):
        base_out = torch.einsum('bkl,kml->bkm', z, self.base)
        per_a = torch.einsum('bkl,kjml->bkjm', z, self.effects)
        if self.action_bias:
            per_a = per_a + self.offsets.unsqueeze(0)
        return base_out + (per_a * a[:, None, :, None]).sum(dim=2)

    def group_lasso(self):
        return self.effects.norm(dim=(2, 3)).sum()


class MonoMLPPredictor(nn.Module):
    def __init__(self, k, l, num_actions, hidden=10):
        super().__init__()
        self.k, self.l = k, l
        self.net = nn.Sequential(
            nn.Linear(k * l + num_actions, hidden), nn.SiLU(),
            nn.Linear(hidden, k * l),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, a):
        b = z.shape[0]
        zf = z.reshape(b, -1)
        return z + self.net(torch.cat([zf, a], dim=-1)).view(b, self.k, self.l)


class YouthJEPA(nn.Module):
    def __init__(self, obs_dim, k=K, l=4, pred_kind='slot_bilinear', ema=0.99, action_bias=True, mono_hidden=10):
        super().__init__()
        self.k, self.l, self.ema = k, l, ema
        self.enc = SlotLinearEncoder(k, obs_dim, l)
        self.target_enc = copy.deepcopy(self.enc)
        for p in self.target_enc.parameters():
            p.requires_grad_(False)
        if pred_kind == 'slot_bilinear':
            self.pred = SlotBilinearPredictor(k, l, k, action_bias=action_bias)
        elif pred_kind == 'mono_mlp':
            self.pred = MonoMLPPredictor(k, l, k, hidden=mono_hidden)
        else:
            raise ValueError(pred_kind)
        self.pred_kind = pred_kind

    def encode(self, x, target=False):
        return (self.target_enc if target else self.enc)(x)

    @torch.no_grad()
    def ema_update(self):
        for p, q in zip(self.enc.parameters(), self.target_enc.parameters()):
            q.mul_(self.ema).add_(p, alpha=1.0 - self.ema)


def vicreg_loss(z, eps=1e-4):
    z = z.reshape(len(z), -1)
    zc = z - z.mean(0, keepdim=True)
    std = torch.sqrt(zc.var(0, unbiased=False) + eps)
    var_loss = F.relu(1.0 - std).mean()
    cov = (zc.T @ zc) / max(1, len(zc) - 1)
    return var_loss + ((cov - torch.diag(torch.diag(cov))) ** 2).mean()


def predictive_infonce(pred, target, tau=0.1, kernel_tau=0.05, soft=True):
    a = F.normalize(pred.reshape(len(pred), -1), dim=-1)
    b = F.normalize(target.reshape(len(target), -1).detach(), dim=-1)
    logits = a @ b.T / tau
    if not soft:
        labels = torch.arange(len(a), device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    with torch.no_grad():
        w = torch.softmax((b @ b.T) / kernel_tau, dim=1)
    return 0.5 * (-(w * F.log_softmax(logits, 1)).sum(1).mean() - (w * F.log_softmax(logits.T, 1)).sum(1).mean())


# ------------------------- Fixed per-slot probes & readout -------------------------

def ridge_fit(X, Y):
    X1 = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    reg = 1e-3 * np.eye(X1.shape[1]); reg[-1, -1] = 0.0
    return np.linalg.solve(X1.T @ X1 + reg, X1.T @ Y)


@torch.no_grad()
def make_probe_bundle(model, train_data):
    dev = next(model.parameters()).device
    ztr = model.encode(torch.as_tensor(train_data['x'], device=dev)).cpu().numpy().astype(np.float64)  # (N,K,L)
    s_tr = train_data['s']
    probes = np.zeros((K, K, model.l + 1, N_STATE))
    for i in range(K):
        probes[i] = ridge_fit(ztr[:, i, :], np.eye(N_STATE)[s_tr]).reshape(model.l + 1, 1, N_STATE).transpose(1, 0, 2)[0:1] if False else 0
    # cleaner explicit loop over target factor j
    for i in range(K):
        for j in range(K):
            probes[i, j] = ridge_fit(ztr[:, i, :], np.eye(N_STATE)[s_tr[:, j]])
    # Compute R2 on training data to fix assignment once and for all
    r2_tr = np.zeros((K, K))
    for i in range(K):
        xi = np.concatenate([ztr[:, i, :], np.ones((len(ztr), 1))], axis=1)
        for j in range(K):
            y = np.eye(N_STATE)[s_tr[:, j]]
            pr = xi @ probes[i, j]
            r2_tr[i, j] = 1.0 - ((pr - y) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12)
    best_perm = max(itertools.permutations(range(K)), key=lambda p: sum(r2_tr[i, p[i]] for i in range(K)))
    slot_for_factor = [0] * K  # factor f -> slot index
    for i, j in enumerate(best_perm):
        slot_for_factor[j] = i
    # Pre-extract probes in factor order: slot_idx_for_factor[f], probe_array[K, l+1, N_STATE]
    pf = np.stack([probes[slot_for_factor[f], f] for f in range(K)], axis=0)  # (K_factors, l+1, 3)
    return dict(probes=probes, slot_for_factor=slot_for_factor, pf=pf, train_r2=r2_tr.tolist())


@torch.no_grad()
def readout_from_z(model, z, tgt_cls, pb):
    z_np = z.detach().cpu().numpy().astype(np.float64)
    n = len(z_np)
    out_pr = np.zeros((K, n, N_STATE))
    for f in range(K):
        i = pb['slot_for_factor'][f]
        xi = np.concatenate([z_np[:, i, :], np.ones((n, 1))], axis=1)
        out_pr[f] = xi @ pb['pf'][f]
    pred = out_pr.argmax(-1).T  # (n, K)
    per_f = (pred == tgt_cls).mean(axis=0)
    # diagnostic R2 matrix on supplied tgt_cls (clearly diagnostic only)
    r2 = np.zeros((K, K))
    for i in range(K):
        xi = np.concatenate([z_np[:, i, :], np.ones((n, 1))], axis=1)
        for j in range(K):
            y = np.eye(N_STATE)[tgt_cls[:, j]]
            pr = xi @ pb['probes'][i, j]
            r2[i, j] = 1.0 - ((pr - y) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12)
    diag_r2 = float(np.mean([r2[i, pb['slot_for_factor'][f]] for i, f in enumerate(range(K)) for _ in [0] if True])) if False else float(np.mean([r2[pb['slot_for_factor'][f], f] for f in range(K)]))
    off_vals = [r2[i, j] for i in range(K) for j in range(K) if i != pb['slot_for_factor'][j]]
    off_r2 = float(np.mean(off_vals))
    return dict(exact=float((pred == tgt_cls).all(axis=1).mean()),
                per_factor=[float(v) for v in per_f], diag_r2=round(diag_r2, 4), off_r2=round(off_r2, 4),
                specificity=round(diag_r2 - off_r2, 4))


@torch.no_grad()
def eval_model(model, test_data, q, ood_roll, pb, max_roll=8):
    dev = next(model.parameters()).device
    x = torch.as_tensor(test_data['x'], device=dev)
    a = torch.as_tensor(test_data['a'], device=dev)
    y = test_data['y']
    s = test_data['s']
    z = model.encode(x)
    z_hat = model.pred(z, a)
    ev_z = readout_from_z(model, z, s, pb)
    ev_p = readout_from_z(model, z_hat, y, pb)

    # closed-loop OOD mental rollout on transitions NEVER in training set
    s0 = ood_roll['s_seq'][:, 0]
    x0 = torch.as_tensor(obs_from_sid(s0, q), device=dev)
    am = torch.as_tensor(ood_roll['a_mat'], device=dev)
    zr = model.encode(x0).detach()
    roll_exact = []
    roll_mf1 = []
    for h in range(max_roll):
        zr = model.pred(zr, am[:, h]).detach()
        tgt = np.stack(np.unravel_index(ood_roll['s_seq'][:, h + 1], (3, 3, 3, 3)), axis=-1)
        rv = readout_from_z(model, zr, tgt, pb)
        roll_exact.append(round(rv['exact'], 4))
        roll_mf1.append(round(float(np.mean(rv['per_factor'])), 4))

    diag_share = None
    if model.pred_kind == 'slot_bilinear':
        eff_n = model.pred.effects.detach().norm(dim=(2, 3)).cpu().numpy()  # (slot, action channel j)
        # align slot rows to factors using slot_for_factor: row for factor f is eff_n[slot_for_factor[f]]
        aligned = np.stack([eff_n[pb['slot_for_factor'][f]] for f in range(K)], axis=0)
        diag_share = float((np.diag(aligned) ** 2).sum() / max((aligned ** 2).sum(), 1e-12))

    zc = z - z.mean(0, keepdim=True)
    sv = torch.linalg.svdvals(zc.reshape(len(zc), -1))
    p = sv / sv.sum().clamp_min(1e-12)
    erank = float(torch.exp(-(p * (p + 1e-12).log()).sum()).cpu())

    return dict(z_exact=ev_z['exact'], p_exact=ev_p['exact'], p_per_factor=ev_p['per_factor'],
                z_spec=ev_z['specificity'], p_spec=ev_p['specificity'], z_diag_r2=ev_z['diag_r2'], p_diag_r2=ev_p['diag_r2'],
                diag_action_share=diag_share, erank=round(erank, 3),
                roll_exact=roll_exact, roll_mf1=roll_mf1)


# ------------------------- Training -------------------------

def train_model(job, device='cuda'):
    seed = job.get('seed', 0)
    torch.manual_seed(seed)
    n_train = job.get('n_train', 128)
    l = job.get('l', 4)
    q, train_rows, train_pid, train_data, test_data = build_splits(n_train, job.get('q_seed', 991), job.get('split_seed', 123))
    train_h = job.get('train_h', 1)
    max_H = max(8, train_h)
    s_tr_w, a_tr_w, am_tr_w = build_walk_windows(train_pid, job.get('n_windows', 8192), max_H, seed + 500)
    ood_roll = dict(zip(['s_seq', 'a_id', 'a_mat'],
                        build_walk_windows(train_pid, job.get('n_ood', 512), 8, seed + 900, only_unseen=True)))

    dev = device
    model = YouthJEPA(K * N_STATE, k=K, l=l, pred_kind=job.get('pred_kind', 'slot_bilinear'),
                      ema=job.get('ema', 0.99), action_bias=job.get('action_bias', True),
                      mono_hidden=job.get('mono_hidden', 10)).to(dev)
    lr = job.get('lr', 3e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    reg = job.get('reg', 'bare_mse')
    w_white = job.get('w_white', {'bare_mse': 0.0, 'sparse_only': 0.0, 'white_sparse': 2.0, 'white_only': 2.0, 'nce_sparse': 0.0}.get(reg, 0.0))
    w_sparse = job.get('w_sparse', {'bare_mse': 0.0, 'sparse_only': 2e-3, 'white_sparse': 2e-3, 'white_only': 0.0, 'nce_sparse': 2e-3}.get(reg, 0.0))
    w_nce = job.get('w_nce', 1.0 if reg == 'nce_sparse' else 0.0)
    hor_weights = job.get('hor_weights', None)  # e.g. 'uniform' or 'decay'

    xw = torch.as_tensor(obs_from_sid(s_tr_w.reshape(-1), q).reshape(len(s_tr_w), max_H + 1, -1), device=dev)
    aw = torch.as_tensor(am_tr_w, device=dev)
    T = job.get('T', 2000)
    bs = min(128, len(xw))
    rng = np.random.default_rng(seed + 77)
    model.train()
    t0 = time.time()
    for step in range(T):
        idx = torch.as_tensor(rng.choice(len(xw), size=bs, replace=False), device=dev)
        z = model.encode(xw[idx, 0])
        loss_norm = job.get('loss_norm', 'raw')
        unit_mode = job.get('unit_recurrence', False)
        z_hat1 = None
        if train_h == 1:
            z_hat = model.pred(z, aw[idx, 0])
            z_hat1 = z_hat
            with torch.no_grad():
                z_next = model.target_enc(xw[idx, 1])
            if loss_norm == 'unit':
                pred_loss = F.mse_loss(F.normalize(z_hat, dim=-1), F.normalize(z_next, dim=-1))
            elif loss_norm == 'mix':
                pred_loss = F.mse_loss(z_hat, z_next) + F.mse_loss(F.normalize(z_hat, dim=-1), F.normalize(z_next, dim=-1))
            else:
                pred_loss = F.mse_loss(z_hat, z_next)
        else:
            losses = []
            for h in range(train_h):
                z = model.pred(z, aw[idx, h])
                if unit_mode:
                    z = F.normalize(z, dim=-1)
                if h == 0:
                    z_hat1 = z
                with torch.no_grad():
                    z_next = model.target_enc(xw[idx, h + 1])
                if loss_norm == 'unit':
                    losses.append(F.mse_loss(F.normalize(z, dim=-1), F.normalize(z_next, dim=-1)))
                elif loss_norm == 'mix':
                    losses.append(F.mse_loss(z, z_next) + F.mse_loss(F.normalize(z, dim=-1), F.normalize(z_next, dim=-1)))
                else:
                    losses.append(F.mse_loss(z, z_next))
            if hor_weights == 'decay':
                wts = torch.tensor([0.8 ** h for h in range(train_h)], device=dev)
                wts = wts / wts.sum()
                pred_loss = sum(w * l_ for w, l_ in zip(wts, losses))
            else:
                pred_loss = sum(losses) / train_h
        loss = pred_loss
        if w_white:
            loss = loss + w_white * vicreg_loss(model.encode(xw[idx, 0]))
        if w_sparse and model.pred_kind == 'slot_bilinear':
            loss = loss + w_sparse * model.pred.group_lasso()
        if w_nce:
            with torch.no_grad():
                z_next_1 = model.target_enc(xw[idx, 1])
            loss = loss + w_nce * predictive_infonce(z_hat1, z_next_1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        model.ema_update()

    model.eval()
    pb = make_probe_bundle(model, train_data)
    ev = eval_model(model, test_data, q, ood_roll, pb, max_roll=8)
    # also per-factor OOD rollout accuracy (does factor 2 survive long imagination?)
    # train probe against 1-step predictions too (predictor-frame probe) as a diagnostic
    pcount = sum(p.numel() for p in model.parameters() if p.requires_grad)
    row = dict(job, pcount=pcount, **ev, train_s=round(time.time() - t0, 2))
    meta = dict(q=q, train_data=train_data, test_data=test_data, pb=pb, ood_roll=ood_roll)
    return model, meta, row


# ------------------------- Rule-shift adaptation (pure self-supervised) -------------------------

def run_adaptation(base_model, meta, job, device='cuda'):
    dev = device
    n_adapt = job.get('n_adapt', 32)
    adapt_steps = job.get('adapt_steps', 160)
    seed = job.get('seed', 0)
    rng = np.random.default_rng(3000 + seed)
    q = meta['q']
    S_ad, A_ad, Y_ad, s_id_ad, a_id_ad, pid_ad = pair_table(ADAPT_RULES)
    perm = rng.permutation(len(S_ad))
    te_idx, pool_idx = perm[:400], perm[400:]
    ad_pool = rng.choice(pool_idx, size=n_adapt, replace=False)

    def pack(idxs):
        x = obs_from_sid(s_id_ad[idxs], q)
        xn = obs_from_sid(np.array([np.ravel_multi_index(Y_ad[i], (3, 3, 3, 3)) for i in idxs]), q)
        return (torch.as_tensor(x, device=dev), torch.as_tensor(A_ad[idxs].astype(np.float32), device=dev),
                torch.as_tensor(xn, device=dev), torch.as_tensor(Y_ad[idxs], dtype=torch.long, device=dev))

    x_ad, a_ad, xn_ad, _ = pack(ad_pool)
    x_te, a_te, xn_te, y_te = pack(te_idx)
    pb = meta['pb']  # frozen probes and fixed assignment from BEFORE adaptation
    sf = pb['slot_for_factor']

    @torch.no_grad()
    def score(m):
        m.eval()
        z_hat = m.pred(m.encode(x_te), a_te).cpu().numpy().astype(np.float64)
        n = len(z_hat)
        out_pr = np.zeros((K, n, N_STATE))
        for f in range(K):
            i = sf[f]
            xi = np.concatenate([z_hat[:, i, :], np.ones((n, 1))], axis=1)
            out_pr[f] = xi @ pb['probes'][i, f]
        pred = out_pr.argmax(-1).T
        ynp = y_te.cpu().numpy()
        pf = (pred == ynp).mean(axis=0)
        unch_ex = float((pred[:, [0, 1, 3]] == ynp[:, [0, 1, 3]]).all(axis=1).mean())
        # target-encoder ceiling readout with frozen probes (how readable new next states are)
        zt_np = m.encode(xn_te, target=True).cpu().numpy().astype(np.float64)
        tpr = np.zeros((K, n, N_STATE))
        for f in range(K):
            i = sf[f]
            xi = np.concatenate([zt_np[:, i, :], np.ones((n, 1))], axis=1)
            tpr[f] = xi @ pb['probes'][i, f]
        t_exact = float((tpr.argmax(-1).T == ynp).all(axis=1).mean())
        t_per_f = (tpr.argmax(-1).T == ynp).mean(axis=0).tolist()
        smse = ((m.pred(m.encode(x_te), a_te) - m.encode(xn_te, target=True)) ** 2).mean(dim=(0, 2)).cpu().numpy().tolist()
        m.train()
        return dict(changed_acc=round(float(pf[2]), 4), unchanged_exact=round(unch_ex, 4),
                    unchanged_mf=round(float(np.mean([pf[0], pf[1], pf[3]])), 4),
                    exact_all=round(float((pred == ynp).all(axis=1).mean()), 4),
                    t_exact=round(t_exact, 4), t_factor2=round(float(t_per_f[2]), 4),
                    te_pred_mse=[round(float(v), 5) for v in smse])

    arms = job.get('adapt_arms', ['full_ft', 'enc_frozen_all_pred', 'effects_only', 'gate_top1', 'gate_top2', 'mono_last_layer'])
    out = {}
    checkpoints = [0, 2, 5, 10, 20, 40, 80, 160]
    adapt_lr = job.get('adapt_lr', 2e-3)
    for arm in arms:
        m = copy.deepcopy(base_model).to(dev)
        m.train()
        if arm == 'full_ft':
            params = list(m.parameters())
            use_ema = True
        elif arm == 'enc_frozen_all_pred':
            for p in m.parameters():
                p.requires_grad_(False)
            for p in m.pred.parameters():
                p.requires_grad_(True)
            params = list(m.pred.parameters())
            use_ema = False
        elif arm in ('effects_only', 'gate_top1', 'gate_top2', 'gate_top1_fullslot', 'gate_top2_fullslot', 'frozen_enc_full_pred'):
            if m.pred_kind != 'slot_bilinear':
                out[arm] = 'n/a'
                continue
            for p in m.parameters():
                p.requires_grad_(False)
            if arm in ('effects_only', 'gate_top1', 'gate_top2'):
                m.pred.effects.requires_grad_(True)
            else:
                m.pred.base.requires_grad_(True)
                m.pred.effects.requires_grad_(True)
                if m.pred.action_bias:
                    m.pred.offsets.requires_grad_(True)
            params = list(m.pred.parameters())
            params = [p for p in params if p.requires_grad]
            use_ema = False
        elif arm == 'mono_last_layer':
            if m.pred_kind != 'mono_mlp':
                out[arm] = 'n/a'
                continue
            for p in m.parameters():
                p.requires_grad_(False)
            for p in m.pred.net[-1].parameters():
                p.requires_grad_(True)
            params = list(m.pred.net[-1].parameters())
            use_ema = False
        else:
            raise ValueError(arm)
        opt = torch.optim.AdamW(params, lr=adapt_lr, weight_decay=0.0)
        traj = []
        done = 0
        for cp in checkpoints:
            if cp > 0:
                for _ in range(cp - done):
                    z = m.encode(x_ad)
                    z_hat = m.pred(z, a_ad)
                    with torch.no_grad():
                        z_next = m.target_enc(xn_ad)
                    if arm.startswith('gate'):
                        mn = 2 if 'top2' in arm else 1
                        # rank slots by their share of prediction error on this batch (fixed factor mapping)
                        err_f = ((z_hat - z_next) ** 2).mean(dim=(0, 2)).detach()
                        # map factor errors into factor order: err_f_in_factor[f] = slot error of slot sf[f]
                        f_err = torch.stack([err_f[sf[f]] for f in range(K)])
                        top_f = torch.topk(f_err, mn).indices  # which FACTORS' slots to update
                        top_slots = [sf[int(f)] for f in top_f]
                        per_slot_loss = ((z_hat - z_next) ** 2).mean(dim=(0, 2))
                        mask = torch.zeros_like(per_slot_loss)
                        mask[top_slots] = 1.0
                        loss = (per_slot_loss * mask).sum() / mn
                    else:
                        loss = F.mse_loss(z_hat, z_next)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    if use_ema:
                        m.ema_update()
                done = cp
            ev = score(m)
            ev['step'] = cp
            traj.append(ev)
        out[arm] = traj
    return out


def _worker(job):
    try:
        m, meta, row = train_model(job, 'cuda')
        if job.get('adapt', False):
            row['adapt'] = run_adaptation(m, meta, job, 'cuda')
        row['key'] = dict(job)
        return row
    except Exception as e:
        import traceback
        return dict(job=job, error=str(e), trace=traceback.format_exc(), key=dict(job))


def run_all_jobs(jobs, out_path, stage_tag, workers=4):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    done_keys = {json.dumps(r['key'], sort_keys=True) for r in rows if 'key' in r and 'error' not in r}
    todo = [j for j in jobs if json.dumps(j, sort_keys=True) not in done_keys]
    t0 = time.time()
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=workers) as pool:
        for i, row in enumerate(pool.imap_unordered(_worker, todo), 1):
            rows.append(row)
            out_path.write_text(json.dumps(rows, indent=1), encoding='utf-8')
            if 'error' in row:
                print(f"[{stage_tag} {i}/{len(todo)}] ERROR: {row['error']}", flush=True)
                continue
            print(f"[{stage_tag} {i}/{len(todo)}] pred={row['pred_kind']} reg={row['reg']} th={row.get('train_h',1)} "
                  f"N={row['n_train']} seed={row['seed']} z_ex={row['z_exact']:.3f} p_ex={row['p_exact']:.3f} "
                  f"spec={row['p_spec']:.3f} r1={row['roll_exact'][0]:.3f} r4={row['roll_exact'][3]:.3f} r8={row['roll_exact'][7]:.3f} "
                  f"dsh={row['diag_action_share'] if row['diag_action_share'] is None else round(row['diag_action_share'],2)} "
                  f"t={row['train_s']}s", flush=True)
    print(f"Stage {stage_tag} finished in {time.time()-t0:.1f}s -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='smoke2')
    ap.add_argument('--out', default='results/first_principles/yp_smoke2.json')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    jobs = []
    if args.stage == 'smoke2':
        for train_h in [1, 4, 8]:
            for reg in ['bare_mse', 'sparse_only', 'white_sparse', 'nce_sparse']:
                jobs.append(dict(pred_kind='slot_bilinear', reg=reg, train_h=train_h, n_train=128, T=2000, l=4,
                                 action_bias=True, seed=0, adapt=(train_h == 4)))
        jobs.append(dict(pred_kind='mono_mlp', reg='white_sparse', train_h=4, n_train=128, T=2000, l=4, seed=0, adapt=True))
    elif args.stage == 's1':
        # Pure MSE survival under multi-step imagination: loss_norm & sparse effect on slot model (4 seeds)
        for train_h in [1, 4, 8]:
            for loss_norm in ['raw', 'unit', 'mix']:
                for reg in ['bare_mse', 'sparse_only']:
                    for seed in [0, 1, 2, 3]:
                        jobs.append(dict(pred_kind='slot_bilinear', reg=reg, train_h=train_h, loss_norm=loss_norm,
                                         n_train=128, T=2000, l=4, action_bias=True, seed=seed))
        # references with proper multi-horizon NCE now fixed
        for train_h in [1, 4, 8]:
            for reg in ['white_sparse', 'nce_sparse']:
                for seed in [0, 1, 2, 3]:
                    jobs.append(dict(pred_kind='slot_bilinear', reg=reg, train_h=train_h, n_train=128, T=2000, l=4,
                                     action_bias=True, seed=seed))
    elif args.stage == 's2_adapt':
        for reg, train_h in [('white_sparse', 1), ('nce_sparse', 1), ('white_sparse', 4), ('nce_sparse', 4)]:
            for seed in [0, 1, 2]:
                jobs.append(dict(pred_kind='slot_bilinear', reg=reg, train_h=train_h, loss_norm='raw',
                                 n_train=128, T=2000, l=4, action_bias=True, seed=seed, adapt=True,
                                 n_adapt=32, adapt_steps=160, adapt_lr=5e-3,
                                 adapt_arms=['full_ft', 'effects_only', 'frozen_enc_full_pred',
                                             'gate_top1_fullslot', 'gate_top2_fullslot']))
        # Strong monolithic controls: NCE / white on train_h=1 (best monolithic base) and mono_last_layer arm
        for reg in ['white_sparse', 'nce_sparse']:
            for seed in [0, 1, 2]:
                jobs.append(dict(pred_kind='mono_mlp', reg=reg, train_h=1, mono_hidden=10,
                                 n_train=128, T=2000, l=4, seed=seed, adapt=True,
                                 n_adapt=32, adapt_steps=160, adapt_lr=5e-3,
                                 adapt_arms=['full_ft', 'enc_frozen_all_pred', 'mono_last_layer']))
    run_all_jobs(jobs, args.out, args.stage, workers=args.workers)


if __name__ == '__main__':
    main()
