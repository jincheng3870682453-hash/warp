"""Causal mutual-squeezing (cross-channel prediction) lab.

Two independent observation channels A and B share a 4-knob Z_3 world state s_t,
driven by self-chosen buttons b_t (exploration signal, never external labels):
    xA_t = fA(s_t) @ QA + beta_bg * gA_t     (gA is A's PRIVATE smooth background)
    xB_t = fB(s_t) @ QB + beta_bg * gB_t     (gB is B's PRIVATE smooth background, independent of gA)

Core mechanism under test:
- Cross prediction: Enc_A(xA_t) -> predict EMA_target Enc_B(xB_{t+1}), and vice versa.
  Since private gA never appears in target Enc_B(xB), private background gets no reward in the target;
  source encoder Enc_A is penalized for wasting coordinates on features that don't predict B.
- Compare against same-channel EMA self-prediction on the EXACT SAME two-view world and decoys.

Strict protocol:
- No contrastive loss, no VICReg/whitening by default (pure MSE + EMA). Optional skeleton arms (circle / Min-of-K).
- Strict per-slot probe evaluation (no joint-probe cheating). Probe labels ONLY used at evaluation.
- Multi-step mental prediction uses a horizon-conditioned predictor given the self-chosen action sequence
  (no ground-truth re-encoding between imagined steps).

All ground-truth factor labels and private decoy g vectors are NEVER fed into model training.
"""
import argparse
import copy
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'research'))

from youth_palace_lab import (
    K, N_STATE, RULES, BASE_RULES, make_probe_bundle, eval_model,
    SlotLinearEncoder, ridge_fit, obs_from_sid,
)
from math_skeleton_lab import to_torus


class TwoViewWorld:
    def __init__(self, device='cuda', beta_bg=1.0, obs_dim=64, d_bg=8, nonlinear=True,
                 world_seed=123, bg_seed=777, rho=0.96, n_steps=60000):
        self.device = device
        self.beta_bg = beta_bg
        self.d_bg = d_bg
        self.obs_dim = obs_dim
        self.rho = rho
        self.n_steps = n_steps
        rng = np.random.default_rng(world_seed)
        rng_bg = np.random.default_rng(bg_seed)

        # Two nonlinear feature maps of the 12-dim one-hot state (distinct for A and B)
        s_all = np.array(np.meshgrid(*[np.arange(3)] * 4, indexing='ij')).reshape(4, -1).T  # (81,4)
        oh_all = np.eye(3, dtype=np.float32)[s_all].reshape(81, -1)
        sig_tab_A = np.tanh(oh_all @ rng.normal(0, 1.2, (12, 48))) @ rng.normal(0, 1 / math.sqrt(48), (48, obs_dim))
        sig_tab_B = np.tanh(oh_all @ rng.normal(0, 1.2, (12, 48))) @ rng.normal(0, 1 / math.sqrt(48), (48, obs_dim))
        if not nonlinear:
            sig_tab_A = oh_all @ rng.normal(0, 1 / math.sqrt(12), (12, obs_dim))
            sig_tab_B = oh_all @ rng.normal(0, 1 / math.sqrt(12), (12, obs_dim))
        sig_tab_A = sig_tab_A / (sig_tab_A.std(0, keepdims=True) + 1e-6)
        sig_tab_B = sig_tab_B / (sig_tab_B.std(0, keepdims=True) + 1e-6)
        self.sig_tab_A = torch.as_tensor(sig_tab_A, dtype=torch.float32, device=device)
        self.sig_tab_B = torch.as_tensor(sig_tab_B, dtype=torch.float32, device=device)

        # Random-walk discrete state driven by random self-chosen binary actions b_t in {0,1}^4
        s = rng.integers(0, 3, size=4)
        b_seq = np.zeros((n_steps, K), dtype=np.float32)
        s_seq = np.zeros((n_steps, K), dtype=np.int64)
        sid_seq = np.zeros(n_steps, dtype=np.int64)
        for t in range(n_steps):
            b = rng.integers(0, 2, size=K)
            s_seq[t] = s
            b_seq[t] = b
            sid_seq[t] = np.ravel_multi_index(tuple(s), (3, 3, 3, 3))
            for i in range(K):
                s[i] = int(RULES[BASE_RULES[i]](int(s[i]), int(b[i])))

        gA = np.zeros((n_steps, d_bg), dtype=np.float32)
        gB = np.zeros((n_steps, d_bg), dtype=np.float32)
        cur_a = rng_bg.normal(0, 1, d_bg)
        cur_b = rng_bg.normal(0, 1, d_bg)
        innov_scale = math.sqrt(1.0 - rho ** 2)
        for t in range(n_steps):
            gA[t] = cur_a
            gB[t] = cur_b
            cur_a = rho * cur_a + innov_scale * rng_bg.normal(0, 1, d_bg)
            cur_b = rho * cur_b + innov_scale * rng_bg.normal(0, 1, d_bg)
        # standardize backgrounds to unit variance so beta_bg is exact RMS amplitude ratio vs signal (=1 std)
        gA = (gA - gA.mean(0)) / gA.std(0)
        gB = (gB - gB.mean(0)) / gB.std(0)

        self.sid = torch.as_tensor(sid_seq, dtype=torch.long, device=device)
        self.s = torch.as_tensor(s_seq, dtype=torch.long, device=device)
        self.b = torch.as_tensor(b_seq, dtype=torch.float32, device=device)
        self.gA = torch.as_tensor(gA, dtype=torch.float32, device=device)
        self.gB = torch.as_tensor(gB, dtype=torch.float32, device=device)
        self.W_bgA = torch.as_tensor(rng_bg.normal(0, 1.0 / math.sqrt(max(d_bg, 1)), (d_bg, obs_dim)).astype(np.float32), device=device)
        self.W_bgB = torch.as_tensor(rng_bg.normal(0, 1.0 / math.sqrt(max(d_bg, 1)), (d_bg, obs_dim)).astype(np.float32), device=device)
        # W entries ~ N(0,1/d_bg): output coords of (g @ W) have expected variance 1 per coordinate -> beta_bg is RMS ratio
        self.xA = self.sig_tab_A[self.sid] + beta_bg * (self.gA @ self.W_bgA)
        self.xB = self.sig_tab_B[self.sid] + beta_bg * (self.gB @ self.W_bgB)

    def state_table(self):
        # state_id -> factor states (81,4)
        arr = np.array(np.meshgrid(*[np.arange(3)] * 4, indexing='ij')).reshape(4, -1).T
        return torch.as_tensor(arr, dtype=torch.long, device=self.device)


class CrossSlotModel(nn.Module):
    """Two view encoders (4 slots x l each) + cross-slot or full-MLP predictors with optional candidates."""
    def __init__(self, obs_dim, k, l, C=1, circle=False, cross_kind='slot', ema=0.99):
        super().__init__()
        self.k, self.l, self.C, self.circle, self.cross_kind, self.ema = k, l, C, circle, cross_kind, ema
        self.encA = SlotLinearEncoder(k, obs_dim, l)
        self.encB = SlotLinearEncoder(k, obs_dim, l)
        self.tA = copy.deepcopy(self.encA)
        self.tB = copy.deepcopy(self.encB)
        for m in (self.tA, self.tB):
            for p in m.parameters():
                p.requires_grad_(False)
        if cross_kind in ('slot', 'local_slot'):
            feat_dim = (l + 1) if cross_kind == 'local_slot' else (l + k)
            self.netAB = nn.Sequential(nn.Linear(feat_dim, 64), nn.SiLU(), nn.Linear(64, C * l))
            self.netBA = nn.Sequential(nn.Linear(feat_dim, 64), nn.SiLU(), nn.Linear(64, C * l))
            self.netAA = nn.Sequential(nn.Linear(feat_dim, 64), nn.SiLU(), nn.Linear(64, C * l))
            self.netBB = nn.Sequential(nn.Linear(feat_dim, 64), nn.SiLU(), nn.Linear(64, C * l))
        else:
            self.netAB = nn.Sequential(nn.Linear(k * l + k, 128), nn.SiLU(), nn.Linear(128, C * k * l))
            self.netBA = nn.Sequential(nn.Linear(k * l + k, 128), nn.SiLU(), nn.Linear(128, C * k * l))
            self.netAA = nn.Sequential(nn.Linear(k * l + k, 128), nn.SiLU(), nn.Linear(128, C * k * l))
            self.netBB = nn.Sequential(nn.Linear(k * l + k, 128), nn.SiLU(), nn.Linear(128, C * k * l))
        self.mode_kind = cross_kind

    def encode_view(self, x, view='A', target=False):
        if view == 'A':
            z = (self.tA if target else self.encA)(x)
        else:
            z = (self.tB if target else self.encB)(x)
        return to_torus(z) if self.circle else z

    def predict_cross_all(self, z_src, b, direction='AB'):
        # returns (C, B, k, l)
        B = len(z_src)
        if self.cross_kind == 'local_slot':
            feat = torch.cat([z_src, b.unsqueeze(-1)], dim=-1)  # (B,k,l+1)
            net = self.netAB if direction == 'AB' else self.netBA
            out = net(feat.reshape(-1, self.l + 1)).view(self.k, B, self.C, self.l).permute(2, 1, 0, 3)
        elif self.cross_kind == 'slot':
            b_exp = b.unsqueeze(1).expand(-1, self.k, -1)
            feat = torch.cat([z_src, b_exp], dim=-1)  # (B,k,l+k)
            net = self.netAB if direction == 'AB' else self.netBA
            out = net(feat.reshape(-1, self.l + self.k)).view(self.k, B, self.C, self.l).permute(2, 1, 0, 3)
        else:
            feat = torch.cat([z_src.reshape(B, -1), b], dim=-1)
            net = self.netAB if direction == 'AB' else self.netBA
            out = net(feat).view(B, self.C, self.k, self.l).permute(1, 0, 2, 3)
        if self.circle:
            out = to_torus(out.reshape(-1, self.l)).view(self.C, B, self.k, self.l)
        return out

    def predict_self_all(self, z_src, b, direction='AA'):
        B = len(z_src)
        if self.cross_kind == 'local_slot':
            feat = torch.cat([z_src, b.unsqueeze(-1)], dim=-1)
            net = self.netAA if direction == 'AA' else self.netBB
            out = net(feat.reshape(-1, self.l + 1)).view(self.k, B, self.C, self.l).permute(2, 1, 0, 3)
        elif self.cross_kind == 'slot':
            b_exp = b.unsqueeze(1).expand(-1, self.k, -1)
            feat = torch.cat([z_src, b_exp], dim=-1)
            net = self.netAA if direction == 'AA' else self.netBB
            out = net(feat.reshape(-1, self.l + self.k)).view(self.k, B, self.C, self.l).permute(2, 1, 0, 3)
        else:
            feat = torch.cat([z_src.reshape(B, -1), b], dim=-1)
            net = self.netAA if direction == 'AA' else self.netBB
            out = net(feat).view(B, self.C, self.k, self.l).permute(1, 0, 2, 3)
        if self.circle:
            out = to_torus(out.reshape(-1, self.l)).view(self.C, B, self.k, self.l)
        return out


def eval_cross_model(model, world, direction='AB', n_eval=3000, start=42000, train_n=1500, pred_mode='cross'):
    """Evaluate source per-slot factor readout, predicted-latent factor accuracy, private decoy R2, and
    auxiliary horizon-head open-loop mental prediction. pred_mode='cross' uses cross predictor to other view;
    pred_mode='self' uses same-view self predictor to own view."""
    device = next(model.parameters()).device
    k = model.k
    s_np = world.s.cpu().numpy()
    sid_np = world.sid.cpu().numpy()

    # Fit probes on target-view current latents (train segment) so cross-predicted latents can be read directly
    idx_tr = torch.arange(start, start + train_n, device=device)
    tgt_enc = model.tB if direction == 'AB' else model.tA
    src_enc = model.encA if direction == 'AB' else model.encB
    with torch.no_grad():
        zt_tr = model.encode_view(world.xB[idx_tr] if direction == 'AB' else world.xA[idx_tr],
                                  view='B' if direction == 'AB' else 'A', target=True).cpu().numpy().astype(np.float64)
    s_tr = s_np[start:start + train_n]
    probes = np.zeros((k, k, model.l + 1, N_STATE))
    for i in range(k):
        for j in range(k):
            probes[i, j] = ridge_fit(zt_tr[:, i], np.eye(N_STATE)[s_tr[:, j]])
    # assignment from target current latents
    r2 = np.zeros((k, k))
    for i in range(k):
        xi = np.concatenate([zt_tr[:, i], np.ones((len(zt_tr), 1))], 1)
        for j in range(k):
            pr = xi @ probes[i, j]
            y = np.eye(N_STATE)[s_tr[:, j]]
            r2[i, j] = 1 - ((pr - y) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12)
    import itertools
    best_perm = max(itertools.permutations(range(k)), key=lambda p: sum(r2[i, p[i]] for i in range(k)))
    # map factor f -> slot i
    slot_for_factor = [0] * k
    for i, j in enumerate(best_perm):
        slot_for_factor[j] = i

    # 1) Source current-state per-slot factor readout (on eval segment)
    idx_ev = torch.arange(start + train_n, start + train_n + n_eval, device=device)
    s_ev = s_np[start + train_n:start + train_n + n_eval]
    with torch.no_grad():
        z_src_ev = src_enc(world.xA[idx_ev] if direction == 'AB' else world.xB[idx_ev])
        z_src_np = z_src_ev.cpu().numpy().astype(np.float64)
    # fit source probes directly on training portion of source current latents to measure source content cleanly
    with torch.no_grad():
        z_src_tr = src_enc(world.xA[idx_tr] if direction == 'AB' else world.xB[idx_tr]).cpu().numpy().astype(np.float64)
    src_probes = np.zeros((k, k, model.l + 1, N_STATE))
    src_r2 = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            src_probes[i, j] = ridge_fit(z_src_tr[:, i], np.eye(N_STATE)[s_tr[:, j]])
            xi_tr = np.concatenate([z_src_tr[:, i], np.ones((len(z_src_tr), 1))], 1)
            y = np.eye(N_STATE)[s_tr[:, j]]
            src_r2[i, j] = 1 - ((xi_tr @ src_probes[i, j] - y) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12)
    best_perm_src = max(itertools.permutations(range(k)), key=lambda p: sum(src_r2[i, p[i]] for i in range(k)))
    diag_s, off_s = [], []
    z_pred_mat = np.zeros((len(s_ev), k, N_STATE))
    for i, j in enumerate(best_perm_src):
        xi = np.concatenate([z_src_np[:, i], np.ones((len(z_src_np), 1))], 1)
        pr = xi @ src_probes[i, j]
        z_pred_mat[:, j] = pr
        diag_s.append(src_r2[i, j])
        off_s.extend([src_r2[i, jj] for jj in range(k) if jj != j])
    src_z_exact = float((z_pred_mat.argmax(-1) == s_ev).all(1).mean())
    src_off_r2 = float(np.mean(off_s))
    src_diag_r2 = float(np.mean(diag_s))
    # Single-factor specificity via R2 difference: each slot's best factor vs second best
    spec_s = float(np.mean([sorted(src_r2[i], reverse=True)[0] - sorted(src_r2[i], reverse=True)[1] for i in range(k)]))

    # Private background leakage from source latents: ridge from flattened z_src_tr -> g of source view
    g_all = world.gA if direction == 'AB' else world.gB
    g_tr = g_all[start:start + train_n].cpu().numpy()
    g_ev = g_all[start + train_n:start + train_n + n_eval].cpu().numpy()
    zf_tr = z_src_tr.reshape(len(z_src_tr), -1)
    zf_ev = z_src_np.reshape(len(z_src_np), -1)
    Wg = ridge_fit(zf_tr, g_tr)
    pg = np.concatenate([zf_ev, np.ones((len(zf_ev), 1))], 1) @ Wg
    dec_r2 = float(1.0 - ((pg - g_ev) ** 2).sum() / max(((g_ev - g_ev.mean(0)) ** 2).sum(), 1e-12))

    # For 'self' mode, read predicted source-view future using SOURCE probes (fitted on source current latents);
    # for 'cross' mode, read cross-view predicted latents using TARGET probes (already built above).
    if pred_mode == 'self':
        use_probes = src_probes
        src_z_cur_tr = z_src_tr
        best_map_self = [0] * k
        for i, j in enumerate(best_perm_src):
            best_map_self[j] = i
        map_idx = best_map_self
        in_view_x = world.xA if direction == 'AB' else world.xB
        tgt_view_for_latents = 'A' if direction == 'AB' else 'B'
    else:
        use_probes = probes
        map_idx = slot_for_factor
        in_view_x = world.xB if direction == 'AB' else world.xA
        tgt_view_for_latents = 'B' if direction == 'AB' else 'A'

    with torch.no_grad():
        z_src_prev = src_enc(world.xA[idx_ev - 1] if direction == 'AB' else world.xB[idx_ev - 1])
        if pred_mode == 'self':
            c_hat1 = model.predict_self_all(z_src_prev, world.b[idx_ev - 1], 'AA' if direction == 'AB' else 'BB')
        else:
            c_hat1 = model.predict_cross_all(z_src_prev, world.b[idx_ev - 1], direction=direction)
        zh1 = c_hat1[0].cpu().numpy().astype(np.float64)
    p_pr = np.zeros((len(s_ev), k, N_STATE))
    for j in range(k):
        i = map_idx[j]
        xi = np.concatenate([zh1[:, i], np.ones((len(zh1), 1))], 1)
        p_pr[:, j] = xi @ use_probes[i, j]
    cross_p_exact = float((p_pr.argmax(-1) == s_ev).all(1).mean())

    # 3) Multi-step open-loop horizon prediction (vectorized auxiliary readout trained on train segment only)
    net_ms = nn.Sequential(nn.Linear(k * model.l + 8 * k + 1, 256), nn.SiLU(), nn.Linear(256, k * model.l)).to(device)
    opt = torch.optim.AdamW(net_ms.parameters(), lr=2e-3, weight_decay=0.0)
    n_tr_pool = train_n - 12
    t_enc = model.tB if tgt_view_for_latents == 'B' else model.tA
    src_view = 'A' if direction == 'AB' else 'B'
    with torch.no_grad():
        # Precompute teacher latents for all time steps once (cheap single forward)
        if tgt_view_for_latents == 'B':
            x_tgt_full = world.xB[start:start + train_n]
        else:
            x_tgt_full = world.xA[start:start + train_n]
        all_t_lat = t_enc(x_tgt_full)
    for it in range(400):
        ii = torch.randint(0, n_tr_pool, (128,), device=device)
        h_idx = torch.tensor([0, 1, 3, 7], device=device)[torch.randint(0, 4, (128,), device=device)]
        acts = torch.stack([world.b[start + ii + h] for h in range(8)], dim=1)  # (B,8,k)
        z0 = src_enc(world.xA[start + ii] if direction == 'AB' else world.xB[start + ii])
        inp = torch.cat([z0.reshape(128, -1), acts.reshape(128, -1), (h_idx + 1).float()[:, None]], dim=-1)
        pred_z = net_ms(inp).view(128, k, model.l)
        tgt_z = all_t_lat[ii + h_idx + 1]
        loss = F.mse_loss(pred_z, tgt_z)
        opt.zero_grad(); loss.backward(); opt.step()
    net_ms.eval()
    ms_ex, ms_mf = {}, {}
    with torch.no_grad():
        base_t = idx_ev - 10
        z0 = src_enc(world.xA[base_t] if direction == 'AB' else world.xB[base_t])
        acts = torch.stack([world.b[base_t + h] for h in range(8)], dim=1)
        for h_target in (1, 2, 4, 8):
            hh = torch.full((len(base_t),), float(h_target), device=device)
            inp = torch.cat([z0.reshape(len(base_t), -1), acts.reshape(len(base_t), -1), hh[:, None]], dim=-1)
            zh = net_ms(inp).view(len(base_t), k, model.l).cpu().numpy().astype(np.float64)
            s_fut = s_np[(base_t + h_target).cpu().numpy()]
            pr = np.zeros((len(zh), k, N_STATE))
            for j in range(k):
                i = map_idx[j]
                xi = np.concatenate([zh[:, i], np.ones((len(zh), 1))], 1)
                pr[:, j] = xi @ use_probes[i, j]
            ms_ex[h_target] = round(float((pr.argmax(-1) == s_fut).all(1).mean()), 4)
            ms_mf[h_target] = round(float((pr.argmax(-1) == s_fut).mean()), 4)

    return dict(src_z_exact=round(src_z_exact, 4), src_spec=round(spec_s, 4),
                src_diag_r2=round(src_diag_r2, 4), src_off_r2=round(src_off_r2, 4),
                decoy_r2=round(dec_r2, 4), cross_p_exact=round(cross_p_exact, 4),
                ms_ex=ms_ex, ms_mf=ms_mf)


def run_cs_job(job, device='cuda'):
    t0 = time.time()
    seed = int(job.get('seed', 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    beta_bg = float(job.get('beta_bg', 1.0))
    l = int(job.get('l', 8))
    dz_slot_circle = bool(job.get('circle', False))
    C = int(job.get('K', 1))
    cross_kind = job.get('cross_kind', 'slot')
    mode = job.get('mode', 'cross')  # 'cross' vs 'self' (same-channel EMA baseline on same data)
    T = int(job.get('T', 3000))
    bs = int(job.get('bs', 128))
    lr = float(job.get('lr', 1.5e-3))
    ema = float(job.get('ema', 0.99))
    soft_tau0 = float(job.get('soft_tau0', 0.02))

    world = TwoViewWorld(device=device, beta_bg=beta_bg, obs_dim=64, d_bg=8,
                         nonlinear=job.get('nonlinear', True), world_seed=job.get('ws', 123),
                         bg_seed=job.get('bg_seed', 777), rho=job.get('rho', 0.96), n_steps=60000)
    model = CrossSlotModel(world.obs_dim, K, l, C=C, circle=dz_slot_circle, cross_kind=cross_kind, ema=ema).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)

    for step in range(1, T + 1):
        idx = torch.randint(100, 50000, (bs,), device=device)
        b_t = world.b[idx]
        zA = model.encode_view(world.xA[idx], 'A')
        zB = model.encode_view(world.xB[idx], 'B')
        with torch.no_grad():
            tA_next = model.encode_view(world.xA[idx + 1], 'A', target=True)
            tB_next = model.encode_view(world.xB[idx + 1], 'B', target=True)

        losses = []
        if mode in ('cross', 'both'):
            cAB = model.predict_cross_all(zA, b_t, 'AB')
            cBA = model.predict_cross_all(zB, b_t, 'BA')
            for cc, tgt in ((cAB, tB_next), (cBA, tA_next)):
                # cc: (C,B,k,l)
                d = (cc - tgt.unsqueeze(0)).pow(2).mean(-1).permute(1, 2, 0)  # (B,k,C)
                if C > 1:
                    tau = soft_tau0 + (0.001 - soft_tau0) * min(1.0, step / (0.4 * T))
                    w = torch.softmax(-d / tau, dim=-1).detach()
                else:
                    w = 1.0
                losses.append((w * d).sum(-1).mean())
        if mode in ('self', 'both'):
            cAA = model.predict_self_all(zA, b_t, 'AA')
            cBB = model.predict_self_all(zB, b_t, 'BB')
            for cc, tgt in ((cAA, tA_next), (cBB, tB_next)):
                d = (cc - tgt.unsqueeze(0)).pow(2).mean(-1).permute(1, 2, 0)
                if C > 1:
                    tau = soft_tau0 + (0.001 - soft_tau0) * min(1.0, step / (0.4 * T))
                    w = torch.softmax(-d / tau, dim=-1).detach()
                else:
                    w = 1.0
                losses.append((w * d).sum(-1).mean())
        loss = sum(losses) / len(losses)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for enc_m, t_m in ((model.encA, model.tA), (model.encB, model.tB)):
                for p, tp in zip(enc_m.parameters(), t_m.parameters()):
                    tp.mul_(ema).add_(p, alpha=1.0 - ema)

    model.eval()
    evAB = eval_cross_model(model, world, direction='AB', pred_mode=mode)
    evBA = eval_cross_model(model, world, direction='BA', pred_mode=mode)
    out = dict(mode=mode, beta_bg=beta_bg, cross_kind=cross_kind, K=C, circle=dz_slot_circle, l=l, T=T, seed=seed,
               ws=job.get('ws', 123), bg_seed=job.get('bg_seed', 777), rho=job.get('rho', 0.96), nonlinear=job.get('nonlinear', True),
               AB=evAB, BA=evBA,
               mean_src_z_ex=round(0.5 * (evAB['src_z_exact'] + evBA['src_z_exact']), 4),
               mean_cross_p_ex=round(0.5 * (evAB['cross_p_exact'] + evBA['cross_p_exact']), 4),
               mean_dec_r2=round(0.5 * (evAB['decoy_r2'] + evBA['decoy_r2']), 4),
               wall_s=round(time.time() - t0, 1))
    return out


def _worker(job):
    torch.cuda.init()
    try:
        r = run_cs_job(job)
        r['job'] = job
        return r
    except Exception:
        import traceback
        return dict(error=traceback.format_exc(), job=job)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='smoke')
    ap.add_argument('--out', default='results/first_principles/cs_smoke.json')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    jobs = []
    if args.stage == 'smoke':
        for cross_kind in ['slot', 'full']:
            for beta_bg in [1.0, 2.0]:
                jobs.append(dict(beta_bg=beta_bg, cross_kind=cross_kind, mode='cross', K=1, circle=False, T=1500, seed=0))
    elif args.stage == 's2_unified':
        # Unified pure-MSE mechanism: cross-view mutual prediction x per-room local button wiring (local_slot)
        # vs self-view local button wiring (isolates cross-view filter contribution) vs local/full without cross.
        for mode in ['cross', 'self']:
            for beta_bg in [0.0, 0.5, 1.0, 2.0]:
                for l in [4, 8]:
                    for seed in range(4):
                        jobs.append(dict(mode=mode, cross_kind='local_slot', beta_bg=beta_bg,
                                         circle=False, K=1, T=5000, seed=seed, l=l))
    elif args.stage == 's1_cross':
        # Cross-channel mutual prediction vs same-channel self prediction on IDENTICAL two-view decoy worlds.
        for mode in ['cross', 'self']:
            for cross_kind in ['slot', 'full']:
                for beta_bg in [0.5, 1.0, 2.0]:
                    for circle in [False, True]:
                        for seed in range(3):
                            jobs.append(dict(mode=mode, cross_kind=cross_kind, beta_bg=beta_bg,
                                             circle=circle, K=1, T=3000, seed=seed, l=8))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    done = {json.dumps(r['job'], sort_keys=True) for r in rows if 'job' in r}
    todo = [j for j in jobs if json.dumps(j, sort_keys=True) not in done]
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_worker, todo), 1):
            rows.append(r)
            out_path.write_text(json.dumps(rows, indent=1), encoding='utf-8')
            if 'error' in r:
                print(f'[{i}/{len(todo)}] ERROR {r["error"][-500:]}', flush=True)
            else:
                print(f'[{args.stage} {i}/{len(todo)}] {r["mode"]} bg={r["beta_bg"]} {r["cross_kind"]} K={r["K"]} cir={r["circle"]} | '
                      f'srcZ={r["mean_src_z_ex"]:.3f} crossP={r["mean_cross_p_ex"]:.3f} decR2={r["mean_dec_r2"]:.3f} '
                      f'ms8={r["AB"]["ms_ex"][8]:.3f}/{r["BA"]["ms_ex"][8]:.3f} ({r["wall_s"]}s)', flush=True)


if __name__ == '__main__':
    main()
