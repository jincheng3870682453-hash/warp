"""Stage-2 nonlinear denoising purifier on SOURCE side only, against FROZEN non-collapsing linear target tower.

Fix vs latent_purifier_lab.py (v1):
- In v1 the trainable purifier was placed inside BOTH student and EMA target towers, which opened the pure-MSE
  target-shrink degeneracy (shrinking/collapsing target latents reduces MSE regardless of content).
- In v2, Stage-1 target encoders (s1A.tenc, s1B.tenc, linear, l=4) are FROZEN for all of Stage 2: target factor
  positions and scale are fixed. Source-side purifier f(z_lin(x_src)) + cross predictor P(f(z), a) must predict
  sg(tenc_other(x_other_next)). Mapping noisy inputs to a constant point now incurs irreducible MSE against a
  varying fixed target, so the purifier must preserve and localize the true factor state.
Pure MSE only; no contrastive, no whitening, no labels.
"""
import argparse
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
ROOT = Path(__file__).resolve().parents[2]

from research.control.youth_palace_lab import (
    K, N_STATE, BASE_RULES, ridge_fit, build_walk_windows,
    obs_from_sid, make_q, make_probe_bundle, readout_from_z,
)
from research.control.local_causal_slots import LocalSlotPredictor, build_slot_world_pairs
from research.control.pure_mse_adapt import phi_features, theta_prior_vec, fast_predict_slot
from research.control.youth_palace_lab import RULES
from research.control.latent_purifier_lab import PerSlotPurifier, Stage1Model


from research.control.local_causal_slots import LocalSlotEncoder


class V2ModelClean(nn.Module):
    def __init__(self, obs_dim, l=4, nonlin=True):
        super().__init__()
        self.l = l
        self.srcEncA = LocalSlotEncoder(K, obs_dim, l)
        self.srcEncB = LocalSlotEncoder(K, obs_dim, l)
        self.purA = PerSlotPurifier(K, l, nonlin=nonlin)
        self.purB = PerSlotPurifier(K, l, nonlin=nonlin)
        self.predAB = LocalSlotPredictor(K, l, local_action=True)
        self.predBA = LocalSlotPredictor(K, l, local_action=True)
        self.predSelfA = LocalSlotPredictor(K, l, local_action=True)
        self.predSelfB = LocalSlotPredictor(K, l, local_action=True)

    def encode(self, x, view, use_pur=True):
        z = (self.srcEncA if view == 'A' else self.srcEncB)(x)
        if use_pur:
            z = (self.purA if view == 'A' else self.purB)(z)
        return z


class FrozenTarget(nn.Module):
    def __init__(self, tenc, l):
        super().__init__()
        self.tenc = tenc
        self.l = l
        for p in self.tenc.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.tenc(x)


class EncShim:
    def __init__(self, enc_fn, l):
        self._enc_fn, self.l = enc_fn, l

    def encode(self, x, target=False):
        return self._enc_fn(x)


def run_v2_job(job, device='cuda'):
    t0 = time.time()
    seed = int(job.get('seed', 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    l = int(job.get('l', 4))
    T1 = int(job.get('T1', 3000))
    T2 = int(job.get('T2', 4000))
    lr = float(job.get('lr', 2e-3))
    ema = float(job.get('ema', 0.99))
    bg2 = float(job.get('bg2', 1.0))
    mode = job.get('mode', 'cross_nonlin')
    self_aux = float(job.get('self_aux', 0.0))
    n_train = int(job.get('n_train', 64))
    max_H, d_bg, obs_dim = 8, 8, 12
    rho = 0.96

    QA, QB = make_q(991), make_q(2027)
    S, A, Y = build_slot_world_pairs(BASE_RULES)
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(S))
    test_idx, pool_idx = perm[:400], perm[400:]
    covered, chosen = set(), []
    pool_list = list(pool_idx)
    rng.shuffle(pool_list)
    need = {(i, s, a) for i in range(K) for s in range(3) for a in range(2)}
    for r in pool_list:
        adds = {(i, int(S[r, i]), int(A[r, i])) for i in range(K)} - covered
        if adds or len(chosen) < n_train:
            chosen.append(r)
            covered |= {(i, int(S[r, i]), int(A[r, i])) for i in range(K)}
        if len(chosen) >= n_train and covered == need:
            break
    train_idx = np.array(chosen[:n_train], dtype=np.int64)
    train_pids = {int(np.ravel_multi_index(tuple(S[r]), (3, 3, 3, 3))) * 16 + int(np.ravel_multi_index(tuple(A[r]), (2, 2, 2, 2))) for r in train_idx}
    s_w, a_w, am_w = build_walk_windows(train_pids, 8192, max_H, seed + 500)
    xw_sigA = torch.as_tensor(obs_from_sid(s_w.reshape(-1), QA).reshape(len(s_w), max_H + 1, -1), dtype=torch.float32, device=device)
    xw_sigB = torch.as_tensor(obs_from_sid(s_w.reshape(-1), QB).reshape(len(s_w), max_H + 1, -1), dtype=torch.float32, device=device)
    aw_t = torch.as_tensor(am_w, dtype=torch.float32, device=device)

    n_bg = 40000
    rng_bgA, rng_bgB = np.random.default_rng(4242), np.random.default_rng(8888)
    def make_ar(rng_bg):
        g = np.zeros((n_bg, d_bg), dtype=np.float32)
        cur = rng_bg.normal(0, 1, d_bg)
        for t in range(n_bg):
            g[t] = cur
            cur = rho * cur + math.sqrt(1 - rho ** 2) * rng_bg.normal(0, 1, d_bg)
        return (g - g.mean(0)) / (g.std(0) + 1e-6)
    WA = torch.as_tensor(rng_bgA.normal(0, 1 / math.sqrt(d_bg), (d_bg, obs_dim)).astype(np.float32), device=device)
    WB = torch.as_tensor(rng_bgB.normal(0, 1 / math.sqrt(d_bg), (d_bg, obs_dim)).astype(np.float32), device=device)
    gA_all = torch.as_tensor(make_ar(rng_bgA), device=device) @ WA
    gB_all = torch.as_tensor(make_ar(rng_bgB), device=device) @ WB

    # ---- Stage 1: clean linear self-view factor localization with EMA target ----
    bg1 = float(job.get('bg1', 0.0))
    s1A = Stage1Model(obs_dim, l, ema).to(device)
    s1B = Stage1Model(obs_dim, l, ema).to(device)
    opt1 = torch.optim.AdamW(list(s1A.parameters()) + list(s1B.parameters()), lr=lr, weight_decay=0.0)
    for step in range(T1):
        idx = torch.randint(0, len(xw_sigA), (128,), device=device)
        boff = torch.randint(0, n_bg - max_H - 5, (128, 1), device=device)[:, 0]
        xA0 = xw_sigA[idx, 0] + bg1 * gA_all[boff]
        xA1 = xw_sigA[idx, 1] + bg1 * gA_all[boff + 1]
        xB0 = xw_sigB[idx, 0] + bg1 * gB_all[boff]
        xB1 = xw_sigB[idx, 1] + bg1 * gB_all[boff + 1]
        loss1 = s1A.forward_loss(xA0, aw_t[idx, 0], xA1) + s1B.forward_loss(xB0, aw_t[idx, 0], xB1)
        opt1.zero_grad(set_to_none=True)
        loss1.backward()
        opt1.step()
        s1A.step_ema()
        s1B.step_ema()

    # ---- Stage 2: freeze target towers (tenc from Stage 1 EMA) AND freeze source linear base or fine-tune? ----
    freeze_lin = bool(job.get('freeze_lin', False))
    nonlin = (mode not in ('cross_linear', 'cross_linear_only'))
    model = V2ModelClean(obs_dim, l, nonlin=nonlin).to(device)
    # Load linear source encoders from Stage-1 student encoders, cross predictors from scratch (near-identity)
    model.srcEncA.load_state_dict(s1A.enc.state_dict())
    model.srcEncB.load_state_dict(s1B.enc.state_dict())
    model.predSelfA.load_state_dict(s1A.pred.state_dict())
    model.predSelfB.load_state_dict(s1B.pred.state_dict())
    for p in list(model.srcEncA.parameters()) + list(model.srcEncB.parameters()):
        p.requires_grad_(not freeze_lin)
    # For linear-only ablation mode='cross_linear_only' remove purifier (pure linear cross-prediction on linear enc)
    use_pur = (mode != 'cross_linear_only')
    if not use_pur:
        for p in list(model.purA.parameters()) + list(model.purB.parameters()):
            p.requires_grad_(False)
    # Target encoders frozen at Stage-1 target encoder weights (never EMA-updated in Stage 2!)
    tA = FrozenTarget(s1A.tenc, l).to(device)
    tB = FrozenTarget(s1B.tenc, l).to(device)

    opt2 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    for step in range(T2):
        idx = torch.randint(0, len(xw_sigA), (128,), device=device)
        boff = torch.randint(0, n_bg - max_H - 5, (128, 1), device=device)[:, 0]
        xA0 = xw_sigA[idx, 0] + bg2 * gA_all[boff]
        xA1 = xw_sigA[idx, 1] + bg2 * gA_all[boff + 1]
        xB0 = xw_sigB[idx, 0] + bg2 * gB_all[boff]
        xB1 = xw_sigB[idx, 1] + bg2 * gB_all[boff + 1]
        a1 = aw_t[idx, 0]
        zA = model.encode(xA0, 'A', use_pur=use_pur)
        zB = model.encode(xB0, 'B', use_pur=use_pur)
        with torch.no_grad():
            tA1 = tA(xA1)
            tB1 = tB(xB1)
        if mode in ('cross_nonlin', 'cross_linear', 'cross_linear_only'):
            loss = F.mse_loss(model.predAB(zA, a1), tB1) + F.mse_loss(model.predBA(zB, a1), tA1)
            if self_aux:
                loss = loss + self_aux * (F.mse_loss(model.predSelfA(zA, a1), tA1) + F.mse_loss(model.predSelfB(zB, a1), tB1))
        elif mode == 'self_nonlin':
            loss = F.mse_loss(model.predSelfA(zA, a1), tA1) + F.mse_loss(model.predSelfB(zB, a1), tB1)
        else:
            raise ValueError(mode)
        opt2.zero_grad(set_to_none=True)
        loss.backward()
        opt2.step()

    # ---- Evaluation ----
    model.eval()
    te_S, te_A, te_Y = S[test_idx], A[test_idx], Y[test_idx]
    rng_te = np.random.default_rng(999)
    n_te = len(te_S)
    gA_te0 = rng_te.normal(0, 1, (n_te, d_bg)).astype(np.float32)
    gB_te0 = rng_te.normal(0, 1, (n_te, d_bg)).astype(np.float32)
    gA_te1 = rho * gA_te0 + math.sqrt(1 - rho ** 2) * rng_te.normal(0, 1, (n_te, d_bg)).astype(np.float32)
    gB_te1 = rho * gB_te0 + math.sqrt(1 - rho ** 2) * rng_te.normal(0, 1, (n_te, d_bg)).astype(np.float32)
    gA_te0_t = torch.as_tensor(gA_te0, device=device) @ WA
    gB_te0_t = torch.as_tensor(gB_te0, device=device) @ WB
    xA_ev = torch.as_tensor(obs_from_sid(np.ravel_multi_index(te_S.T, (3, 3, 3, 3)), QA), dtype=torch.float32, device=device) + bg2 * gA_te0_t
    xB_ev = torch.as_tensor(obs_from_sid(np.ravel_multi_index(te_S.T, (3, 3, 3, 3)), QB), dtype=torch.float32, device=device) + bg2 * gB_te0_t
    # Probes: target factor positions from frozen target encoder tA/tB on clean train-pool states!
    probe_rows = pool_idx[:min(1200, len(pool_idx))]
    probe_clean_x = {
        'A': torch.as_tensor(obs_from_sid(np.ravel_multi_index(S[probe_rows].T, (3, 3, 3, 3)), QA), dtype=torch.float32, device=device),
        'B': torch.as_tensor(obs_from_sid(np.ravel_multi_index(S[probe_rows].T, (3, 3, 3, 3)), QB), dtype=torch.float32, device=device),
    }
    # Build probes in TWO coordinate frames (all fitted ONLY on disjoint train-pool states):
    #  (a) target_probes: frozen target encoder clean latents -> for evaluating cross-predicted vectors (which live in target frame)
    #  (b) pur_probes: model.encode(...) OWN purifier/student output frame on clean train states -> for evaluating purifier latents
    def fit_slot_probes(zt, s_tr):
        import itertools
        pr = np.zeros((K, K, l + 1, N_STATE))
        for i in range(K):
            for j in range(K):
                pr[i, j] = ridge_fit(zt[:, i, :], np.eye(N_STATE)[s_tr[:, j]])
        r2_tr = np.zeros((K, K))
        for i in range(K):
            xi = np.concatenate([zt[:, i, :], np.ones((len(zt), 1))], 1)
            for j in range(K):
                y = np.eye(N_STATE)[s_tr[:, j]]
                r2_tr[i, j] = 1 - ((xi @ pr[i, j] - y) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12)
        perm_best = max(itertools.permutations(range(K)), key=lambda p: sum(r2_tr[i, p[i]] for i in range(K)))
        s2f = [0] * K
        for i, j in enumerate(perm_best):
            s2f[j] = i
        return dict(probes=pr, s2f=s2f, r2_tr=r2_tr)

    target_probes, pur_probes, pur_probes_noisy = {}, {}, {}
    probe_noise_x = {
        'A': probe_clean_x['A'] + bg2 * gA_all[:len(probe_clean_x['A'])],
        'B': probe_clean_x['B'] + bg2 * gB_all[:len(probe_clean_x['B'])],
    }
    for v, tmod in (('A', tA), ('B', tB)):
        with torch.no_grad():
            zt = tmod(probe_clean_x[v]).cpu().numpy().astype(np.float64)
            zp_clean = model.encode(probe_clean_x[v], v, use_pur=use_pur).cpu().numpy().astype(np.float64)
            zp_noisy = model.encode(probe_noise_x[v], v, use_pur=use_pur).cpu().numpy().astype(np.float64)
        target_probes[v] = fit_slot_probes(zt, S[probe_rows])
        pur_probes[v] = fit_slot_probes(zp_clean, S[probe_rows])
        pur_probes_noisy[v] = fit_slot_probes(zp_noisy, S[probe_rows])

    def read_with_probes(z_np, labels, bundle):
        out_pr = np.zeros((len(z_np), K, N_STATE))
        for f in range(K):
            i = bundle['s2f'][f]
            xi = np.concatenate([z_np[:, i, :], np.ones((len(z_np), 1))], 1)
            out_pr[:, f] = xi @ bundle['probes'][i, f]
        pred = out_pr.argmax(-1)
        per_f = (pred == labels).mean(0)
        return round(float((pred == labels).all(1).mean()), 4), [round(float(x), 4) for x in per_f], round(float(per_f.mean()), 4)

    ood_s, ood_a, ood_am = build_walk_windows(set(int(x) for x in range(81 * 16)) - train_pids, 512, 8, seed + 900, only_unseen=True)
    ood_am_t = torch.as_tensor(ood_am, device=device)
    rng_o = np.random.default_rng(777)
    ood_x0 = {
        'A': torch.as_tensor(obs_from_sid(ood_s[:, 0], QA), dtype=torch.float32, device=device) + bg2 * (torch.as_tensor(rng_o.normal(0, 1, (len(ood_s), d_bg)).astype(np.float32), device=device) @ WA),
        'B': torch.as_tensor(obs_from_sid(ood_s[:, 0], QB), dtype=torch.float32, device=device) + bg2 * (torch.as_tensor(rng_o.normal(0, 1, (len(ood_s), d_bg)).astype(np.float32), device=device) @ WB),
    }
    cf_s_base = np.random.default_rng(777).integers(0, 3, size=(256, K))
    te_a_t = torch.as_tensor(te_A.astype(np.float32), device=device)

    ev = {}
    for v in ('A', 'B'):
        other = 'B' if v == 'A' else 'A'
        x_ev = xA_ev if v == 'A' else xB_ev
        x_clean = torch.as_tensor(obs_from_sid(np.ravel_multi_index(te_S.T, (3, 3, 3, 3)), QA if v == 'A' else QB), dtype=torch.float32, device=device)
        g_ev = (gA_te0_t if v == 'A' else gB_te0_t).cpu().numpy()
        with torch.no_grad():
            z_cur = model.encode(x_ev, v, use_pur=use_pur)
            z_clean = model.encode(x_clean, v, use_pur=use_pur)
            z_noisy_ex, _, z_noisy_mf = read_with_probes(z_cur.cpu().numpy(), te_S, pur_probes[v])
            z_ex_np, _, z_mf_np = read_with_probes(z_cur.cpu().numpy(), te_S, pur_probes_noisy[v])
            z_clean_ex, _, _ = read_with_probes(z_clean.cpu().numpy(), te_S, pur_probes[v])
            z_self_hat = (model.predSelfA if v == 'A' else model.predSelfB)(z_cur, te_a_t)
            z_cross_hat = (model.predAB if v == 'A' else model.predBA)(z_cur, te_a_t)
            sp_ex, _, sp_mf = read_with_probes(z_self_hat.cpu().numpy(), te_Y, target_probes[v])
            cp_ex, _, cp_mf = read_with_probes(z_cross_hat.cpu().numpy(), te_Y, target_probes[other])
            zc = model.encode(ood_x0[v], v, use_pur=use_pur).detach()
            cur_sp = v
            cross_r = []
            for h in range(8):
                if cur_sp == 'A':
                    zc = model.predAB(zc, ood_am_t[:, h]).detach()
                    sp_v = 'B'
                else:
                    zc = model.predBA(zc, ood_am_t[:, h]).detach()
                    sp_v = 'A'
                tgt_cls = np.stack(np.unravel_index(ood_s[:, h + 1], (3, 3, 3, 3)), axis=-1)
                r_h, _, _ = read_with_probes(zc.cpu().numpy(), tgt_cls, target_probes[sp_v])
                cross_r.append(r_h)
                cur_sp = sp_v

        zf = z_cur.reshape(len(z_cur), -1).cpu().numpy().astype(np.float64)
        half = len(zf) // 2
        Wg = ridge_fit(zf[:half], g_ev[:half])
        pg = np.concatenate([zf[half:], np.ones((len(zf) - half, 1))], 1) @ Wg
        gt = g_ev[half:]
        dec_r2 = float(1 - ((pg - gt) ** 2).sum() / max(((gt - gt.mean(0)) ** 2).sum(), 1e-12))

        sens = np.zeros((K, K))
        for j in range(K):
            s_mod = cf_s_base.copy()
            s_mod[:, j] = (s_mod[:, j] + 1) % 3
            xx0 = torch.as_tensor(obs_from_sid(np.ravel_multi_index(cf_s_base.T, (3, 3, 3, 3)), QA if v == 'A' else QB), dtype=torch.float32, device=device)
            xx1 = torch.as_tensor(obs_from_sid(np.ravel_multi_index(s_mod.T, (3, 3, 3, 3)), QA if v == 'A' else QB), dtype=torch.float32, device=device)
            with torch.no_grad():
                sens[:, j] = (model.encode(xx1, v, use_pur=use_pur) - model.encode(xx0, v, use_pur=use_pur)).pow(2).sum(-1).sqrt().mean(0).cpu().numpy()
        sel_diag = float(np.mean([sens[i, i] ** 2 / max((sens[i] ** 2).sum(), 1e-12) for i in range(K)]))
        ev[v] = dict(z_ex=z_noisy_ex, z_mf=z_noisy_mf, z_ex_np=z_ex_np, z_mf_np=z_mf_np, z_clean_ex=z_clean_ex,
                     self_p_ex=sp_ex, self_mf=sp_mf, cross_p_ex=cp_ex, cross_mf=cp_mf,
                     cross_roll8=round(cross_r[-1], 4), cross_roll_mean=round(float(np.mean(cross_r)), 4),
                     dec_r2=round(dec_r2, 4), sens_sel_diag=round(sel_diag, 4),
                     tgt_probe_diag_r2=round(float(np.mean([target_probes[v]['r2_tr'][target_probes[v]['s2f'][f], f] for f in range(K)])), 4))

    avg = {k_: round(0.5 * (ev['A'][k_] + ev['B'][k_]), 4) for k_ in ev['A']}
    adapt_out = None
    if job.get('adapt', False):
        # Closed-form one-shot local parameter adaptation of cross predictor P_AB (frozen purifier, frozen target)
        # New venue rules: factor 2 rule 2->4 (and in another venue factors 0 and 3 both change)
        S_ad, A_ad, _ = build_slot_world_pairs(BASE_RULES)
        from research.control.youth_palace_lab import RULES as _R
        rng_ad = np.random.default_rng(3000 + seed)

        n_ad, lam = 32, 1e-3
        rng_v = np.random.default_rng(555)
        gb1 = rho * rng_v.normal(0, 1, (len(S_ad), d_bg)).astype(np.float32) + math.sqrt(1 - rho ** 2) * rng_v.normal(0, 1, (len(S_ad), d_bg)).astype(np.float32)
        xA_v = torch.as_tensor(obs_from_sid(np.ravel_multi_index(S_ad.T, (3, 3, 3, 3)), QA), dtype=torch.float32, device=device)
        perm_v = rng_v.permutation(len(S_ad))
        te_idx = perm_v[:400]
        pool_v = perm_v[400:]
        ad_idx = rng_v.choice(pool_v, size=n_ad, replace=False)
        with torch.no_grad():
            zsrc_all = model.encode(xA_v, 'A', use_pur=True)
        results = {}
        for venue_name, rules_mod, changed_f in [
            ('one_slot_f2', [0, 0, 4, 0], [2]),
            ('two_slot_f0f3', [4, 0, 0, 4], [0, 3]),
        ]:
            Sy2 = np.zeros_like(S_ad)
            for f in range(K):
                Sy2[:, f] = _R[rules_mod[f]](S_ad[:, f], A_ad[:, f])
            xB_next_venue = torch.as_tensor(obs_from_sid(np.ravel_multi_index(Sy2.T, (3, 3, 3, 3)), QB), dtype=torch.float32, device=device) + bg2 * (torch.as_tensor(gb1, device=device) @ WB)
            with torch.no_grad():
                ztgt_v = tB(xB_next_venue)
            th_list = [theta_prior_vec(model.predAB, i) for i in range(K)]
            for i in range(K):
                zs = zsrc_all[ad_idx, i]
                aa = torch.as_tensor(A_ad[ad_idx, i].astype(np.float32), device=device)
                phi = phi_features(zs, aa)
                X = phi[:, 0, :]
                Yt = ztgt_v[ad_idx, i]
                th_prior_m = th_list[i].T
                resid = Yt - X @ th_prior_m
                G = X.T @ X + lam * torch.eye(X.shape[1], device=device)
                delta = torch.linalg.solve(G, X.T @ resid)
                th_list[i] = th_list[i] + delta.T
            with torch.no_grad():
                z_test_src = zsrc_all[te_idx]
                a_test = torch.as_tensor(A_ad[te_idx].astype(np.float32), device=device)
                z_hat_te = torch.stack([fast_predict_slot(z_test_src[:, i], a_test[:, i], th_list[i]) for i in range(K)], dim=1).cpu().numpy()
            b = target_probes['B']
            out_pr = np.zeros((len(te_idx), K, N_STATE))
            for f in range(K):
                ii = b['s2f'][f]
                xi = np.concatenate([z_hat_te[:, ii], np.ones((len(z_hat_te), 1))], 1)
                out_pr[:, f] = xi @ b['probes'][ii, f]
            pred_lbl = out_pr.argmax(-1)
            unch_f = [f for f in range(K) if f not in changed_f]
            ch_acc = float(np.mean([(pred_lbl[:, f] == Sy2[te_idx, f]).mean() for f in changed_f]))
            un_acc = float((pred_lbl[:, unch_f] == Sy2[te_idx][:, unch_f]).all(1).mean())
            results[venue_name] = dict(ch=round(ch_acc, 4), un=round(un_acc, 4))
        adapt_out = results
    return dict(job=job, mode=mode, seed=seed, l=l, bg1=bg1, bg2=bg2, T1=T1, T2=T2, lr=lr, freeze_lin=freeze_lin,
                adapt=adapt_out,
                avg=avg, viewA=ev['A'], viewB=ev['B'], wall_s=round(time.time() - t0, 1))


def _worker(job):
    try:
        torch.cuda.init()
        return run_v2_job(job)
    except Exception:
        import traceback
        return dict(error=traceback.format_exc(), job=job)


def job_key(j):
    return json.dumps(j, sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='smoke')
    ap.add_argument('--out', default='results/first_principles/pur_v2_smoke.json')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    jobs = []
    if args.stage == 'smoke':
        for bg2 in [0.5, 1.0]:
            for mode, saux in [('cross_nonlin', 0.0), ('cross_nonlin', 0.2), ('cross_linear_only', 0.0), ('self_nonlin', 0.0)]:
                jobs.append(dict(mode=mode, self_aux=saux, bg2=bg2, T1=3000, T2=3000, seed=0))
    elif args.stage == 's1_v2':
        for bg2 in [0.5, 1.0, 2.0]:
            for mode, saux in [
                ('cross_nonlin', 0.0),
                ('cross_nonlin', 0.2),
                ('cross_linear_only', 0.0),
                ('self_nonlin', 0.0),
            ]:
                for seed in range(4):
                    jobs.append(dict(mode=mode, self_aux=saux, bg2=bg2, T1=3000, T2=4000, seed=seed))

    elif args.stage == 's2_long':
        # Longer Stage-2 cross-view purifier training, 6 seeds per cell, lr=1e-3 vs 2e-3
        for bg2 in [0.5, 1.0, 2.0]:
            for lr_v in [1e-3, 2e-3]:
                for seed in range(6):
                    jobs.append(dict(mode='cross_nonlin', self_aux=0.0, bg2=bg2, lr=lr_v,
                                     T1=3000, T2=12000, seed=seed))

    elif args.stage == 's3_t1_8k':
        # Ensure Stage-1 target teacher is fully linearly separable before Stage-2 purification
        for bg2 in [0.5, 1.0, 2.0]:
            for seed in range(6):
                jobs.append(dict(mode='cross_nonlin', self_aux=0.0, bg2=bg2, lr=2e-3,
                                 T1=8000, T2=8000, seed=seed))

    elif args.stage == 's4_adapt':
        for bg2 in [0.5, 1.0]:
            for seed in range(6):
                jobs.append(dict(mode='cross_nonlin', self_aux=0.0, bg2=bg2, lr=2e-3,
                                 T1=8000, T2=8000, seed=seed, adapt=True))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    done = {job_key(r['job']) for r in rows if isinstance(r.get('job'), dict) and 'error' not in r}
    todo = [j for j in jobs if job_key(j) not in done]
    print(f'Total {len(jobs)} jobs, already done {len(done)}, to run {len(todo)}', flush=True)

    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_worker, todo), 1):
            if 'error' in r:
                print(f'[{i}/{len(todo)}] ERROR {r.get("error", "")[:300]}', flush=True)
            else:
                a = r['avg']
                print(f'[{i}/{len(todo)}] {r["mode"]:17s} aux={r["job"].get("self_aux",0)} bg={r["bg2"]} s={r["seed"]} z={a["z_ex"]:.3f} zCln={a["z_clean_ex"]:.3f} '
                      f'xP={a["cross_p_ex"]:.3f} sP={a["self_p_ex"]:.3f} xR8={a["cross_roll8"]:.3f} '
                      f'sel={a["sens_sel_diag"]:.3f} decR2={a["dec_r2"]:.3f} (tR2={a["tgt_probe_diag_r2"]:.3f}, {r["wall_s"]}s)', flush=True)
            rows.append(r)
            out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
