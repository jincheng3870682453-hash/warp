"""Stage-1 linear factor localization + Stage-2 nonlinear latent purifier trained by cross-view MSE.

Stage 1: per-slot linear encoder (l=4) with local-button bilinear self-prediction -> crisp factor modules.
Stage 2: freeze linear encoders; add per-slot residual purifier f(z) = z + W2 act(W1 z + b1) + b2
         (zero-init W2, b2 => exact identity at Stage-2 start). Target tower uses EMA copy of purifier.
         Train by pure cross-view MSE (A->tB and B->tA) with local button wiring. NO contrastive/VICReg/labels.

Controls with identical Stage-1 initialization and budget:
  mode='cross_nonlin' : cross-view target + nonlinear purifier (act=SiLU)
  mode='cross_linear' : cross-view target + linear residual purifier (act=identity, W2 free -> linear map)
  mode='self_nonlin'  : self-view target + nonlinear purifier (same params/budget, no cross-view)
  mode='freeze_only'  : freeze linear encoders, NO purifier, cross-view predictors only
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
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'research'))

from youth_palace_lab import (
    K, N_STATE, BASE_RULES, ridge_fit, build_walk_windows,
    obs_from_sid, make_q, make_probe_bundle, readout_from_z,
)
from local_causal_slots import LocalSlotEncoder, LocalSlotPredictor, build_slot_world_pairs


class PerSlotPurifier(nn.Module):
    def __init__(self, k, l, hidden=32, nonlin=True):
        super().__init__()
        self.k, self.l, self.nonlin = k, l, nonlin
        self.w1 = nn.Parameter(torch.randn(k, l, hidden) * (1.0 / math.sqrt(l)))
        self.b1 = nn.Parameter(torch.zeros(k, hidden))
        self.w2 = nn.Parameter(torch.zeros(k, hidden, l))  # zero-init => exact identity
        self.b2 = nn.Parameter(torch.zeros(k, l))

    def forward(self, z):
        # z: (B,K,l)
        h = torch.einsum('bkl,klp->bkp', z, self.w1) + self.b1.unsqueeze(0)
        if self.nonlin:
            h = F.silu(h)
        out = torch.einsum('bkp,kpl->bkl', h, self.w2) + self.b2.unsqueeze(0)
        return z + out


class PurifierModel(nn.Module):
    def __init__(self, obs_dim, l=4, ema=0.99, nonlin=True):
        super().__init__()
        self.k, self.l, self.ema = K, l, ema
        self.linA = LocalSlotEncoder(K, obs_dim, l)
        self.linB = LocalSlotEncoder(K, obs_dim, l)
        self.purA = PerSlotPurifier(K, l, nonlin=nonlin)
        self.purB = PerSlotPurifier(K, l, nonlin=nonlin)
        self.tpA = PerSlotPurifier(K, l, nonlin=nonlin)
        self.tpB = PerSlotPurifier(K, l, nonlin=nonlin)
        self.tpA.load_state_dict(self.purA.state_dict())
        self.tpB.load_state_dict(self.purB.state_dict())
        for p in list(self.tpA.parameters()) + list(self.tpB.parameters()):
            p.requires_grad_(False)
        # Self predictors for Stage 1 and self-mode Stage 2
        self.predSelfA = LocalSlotPredictor(K, l, local_action=True)
        self.predSelfB = LocalSlotPredictor(K, l, local_action=True)
        self.predAB = LocalSlotPredictor(K, l, local_action=True)
        self.predBA = LocalSlotPredictor(K, l, local_action=True)

    def encode_s1(self, x, view):
        return (self.linA if view == 'A' else self.linB)(x)

    def encode_s1_target(self, x, view):
        return (self.linA if view == 'A' else self.linB)(x)  # Stage 1 uses EMA target? Use separate tlin for clean EMA

    def encode(self, x, view, target=False, use_pur=True):
        lin = self.linA if view == 'A' else self.linB
        pur = (self.tpA if view == 'A' else self.tpB) if target else (self.purA if view == 'A' else self.purB)
        z = lin(x)
        return pur(z) if use_pur else z

    @torch.no_grad()
    def ema_purifier(self):
        for pur, tp in ((self.purA, self.tpA), (self.purB, self.tpB)):
            for p, tp_ in zip(pur.parameters(), tp.parameters()):
                tp_.mul_(self.ema).add_(p, alpha=1.0 - self.ema)


class Stage1Model(nn.Module):
    """Separate Stage-1 model so its EMA target encoder is exact."""
    def __init__(self, obs_dim, l=4, ema=0.99):
        super().__init__()
        self.enc = LocalSlotEncoder(K, obs_dim, l)
        self.tenc = LocalSlotEncoder(K, obs_dim, l)
        self.tenc.load_state_dict(self.enc.state_dict())
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        self.pred = LocalSlotPredictor(K, l, local_action=True)
        self.ema = ema

    def forward_loss(self, x0, a, x1):
        with torch.no_grad():
            zt = self.tenc(x1)
        return F.mse_loss(self.pred(self.enc(x0), a), zt)

    @torch.no_grad()
    def step_ema(self):
        for p, tp in zip(self.enc.parameters(), self.tenc.parameters()):
            tp.mul_(self.ema).add_(p, alpha=1.0 - self.ema)


class EncShim:
    def __init__(self, model, view, target=False):
        self.model, self.view, self.target = model, view, target
        self.l = model.l

    def encode(self, x, target=False):
        return self.model.encode(x, self.view, target or self.target)

    def parameters(self):
        return self.model.purA.parameters() if self.view == 'A' else self.model.purB.parameters()


def run_purifier_job(job, device='cuda'):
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

    # ---- Stage 1: clean linear self-view factor localization (bg1=0 default; allow bg1 override) ----
    bg1 = float(job.get('bg1', 0.0))
    s1A = Stage1Model(obs_dim, l, ema).to(device)
    s1B = Stage1Model(obs_dim, l, ema).to(device)
    opt1 = torch.optim.AdamW(list(s1A.parameters()) + list(s1B.parameters()), lr=lr, weight_decay=0.0)
    for step in range(T1):
        idx = torch.randint(0, len(xw_sigA), (128,), device=device)
        boff = torch.randint(0, n_bg - max_H - 5, (128, 1), device=device)
        xA1 = xw_sigA[idx, 0] + bg1 * gA_all[(boff[:, 0])]
        xA2 = xw_sigA[idx, 1] + bg1 * gA_all[(boff[:, 0] + 1)]
        xB1 = xw_sigB[idx, 0] + bg1 * gB_all[(boff[:, 0])]
        xB2 = xw_sigB[idx, 1] + bg1 * gB_all[(boff[:, 0] + 1)]
        loss1 = s1A.forward_loss(xA1, aw_t[idx, 0], xA2) + s1B.forward_loss(xB1, aw_t[idx, 0], xB2)
        opt1.zero_grad(set_to_none=True)
        loss1.backward()
        opt1.step()
        s1A.step_ema()
        s1B.step_ema()

    # ---- Stage 2: freeze linear encoders, attach purifier ----
    nonlin = (mode != 'cross_linear')
    model = PurifierModel(obs_dim, l, ema, nonlin=nonlin).to(device)
    model.linA.load_state_dict(s1A.enc.state_dict())
    model.linB.load_state_dict(s1B.enc.state_dict())
    # Copy Stage-1 self predictors for warm start in self modes
    model.predSelfA.load_state_dict(s1A.pred.state_dict())
    model.predSelfB.load_state_dict(s1B.pred.state_dict())
    for p in list(model.linA.parameters()) + list(model.linB.parameters()):
        p.requires_grad_(False)

    use_pur = (mode != 'freeze_only')
    for p in model.purA.parameters():
        p.requires_grad_(use_pur)
    for p in model.purB.parameters():
        p.requires_grad_(use_pur)

    params = [p for p in model.parameters() if p.requires_grad]
    opt2 = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    for step in range(T2):
        idx = torch.randint(0, len(xw_sigA), (128,), device=device)
        boff = torch.randint(0, n_bg - max_H - 5, (128, 1), device=device)[:, 0]
        xA0 = xw_sigA[idx, 0] + bg2 * gA_all[boff]
        xA1 = xw_sigA[idx, 1] + bg2 * gA_all[boff + 1]
        xB0 = xw_sigB[idx, 0] + bg2 * gB_all[boff]
        xB1 = xw_sigB[idx, 1] + bg2 * gB_all[boff + 1]
        a1 = aw_t[idx, 0]
        zA = model.encode(xA0, 'A', target=False, use_pur=use_pur)
        zB = model.encode(xB0, 'B', target=False, use_pur=use_pur)
        with torch.no_grad():
            tA1 = model.encode(xA1, 'A', target=True, use_pur=use_pur)
            tB1 = model.encode(xB1, 'B', target=True, use_pur=use_pur)
        if mode in ('cross_nonlin', 'cross_linear', 'freeze_only'):
            loss = F.mse_loss(model.predAB(zA, a1), tB1) + F.mse_loss(model.predBA(zB, a1), tA1)
        elif mode == 'self_nonlin':
            loss = F.mse_loss(model.predSelfA(zA, a1), tA1) + F.mse_loss(model.predSelfB(zB, a1), tB1)
        else:
            raise ValueError(mode)
        opt2.zero_grad(set_to_none=True)
        loss.backward()
        opt2.step()
        model.ema_purifier()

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
    gA_te1_t = torch.as_tensor(gA_te1, device=device) @ WA
    gB_te0_t = torch.as_tensor(gB_te0, device=device) @ WB
    gB_te1_t = torch.as_tensor(gB_te1, device=device) @ WB
    xA_ev = torch.as_tensor(obs_from_sid(np.ravel_multi_index(te_S.T, (3, 3, 3, 3)), QA), dtype=torch.float32, device=device) + bg2 * gA_te0_t
    xB_ev = torch.as_tensor(obs_from_sid(np.ravel_multi_index(te_S.T, (3, 3, 3, 3)), QB), dtype=torch.float32, device=device) + bg2 * gB_te0_t
    probe_rows = pool_idx[:1200]
    probe_clean_x = {
        'A': torch.as_tensor(obs_from_sid(np.ravel_multi_index(S[probe_rows].T, (3, 3, 3, 3)), QA), dtype=torch.float32, device=device),
        'B': torch.as_tensor(obs_from_sid(np.ravel_multi_index(S[probe_rows].T, (3, 3, 3, 3)), QB), dtype=torch.float32, device=device),
    }
    probes = {}
    for v in ('A', 'B'):
        for tg in (True, False):
            probes[(v, tg)] = make_probe_bundle(EncShim(model, v, tg), dict(x=probe_clean_x[v].cpu().numpy(), s=S[probe_rows]))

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
        g_ev = (gA_te0_t if v == 'A' else gB_te0_t).cpu().numpy()
        pb_cur = probes[(v, False)]
        pb_tgt_self = probes[(v, True)]
        pb_tgt_other = probes[(other, True)]
        with torch.no_grad():
            z_cur = model.encode(x_ev, v, target=False, use_pur=use_pur)
            ev_z = readout_from_z(EncShim(model, v), z_cur, te_S, pb_cur)
            # Also evaluate on clean input to verify purifier didn't distort factor geometry on clean data
            x_clean = torch.as_tensor(obs_from_sid(np.ravel_multi_index(te_S.T, (3, 3, 3, 3)), QA if v == 'A' else QB), dtype=torch.float32, device=device)
            z_clean = model.encode(x_clean, v, target=False, use_pur=use_pur)
            ev_z_clean = readout_from_z(EncShim(model, v), z_clean, te_S, pb_cur)
            z_self_hat = (model.predSelfA if v == 'A' else model.predSelfB)(z_cur, te_a_t)
            z_cross_hat = (model.predAB if v == 'A' else model.predBA)(z_cur, te_a_t)
            ev_sp = readout_from_z(EncShim(model, v, True), z_self_hat, te_Y, pb_tgt_self)
            ev_cp = readout_from_z(EncShim(model, other, True), z_cross_hat, te_Y, pb_tgt_other)
            # Self rollout 8 steps and cross ping-pong rollout 8 steps
            zr = model.encode(ood_x0[v], v, target=False, use_pur=use_pur)
            self_r = []
            for h in range(8):
                zr = (model.predSelfA if v == 'A' else model.predSelfB)(zr, ood_am_t[:, h]).detach()
                tgt_cls = np.stack(np.unravel_index(ood_s[:, h + 1], (3, 3, 3, 3)), axis=-1)
                self_r.append(readout_from_z(EncShim(model, v, True), zr, tgt_cls, pb_tgt_self)['exact'])
            cur_sp = v
            zc = model.encode(ood_x0[v], v, target=False, use_pur=use_pur)
            cross_r = []
            for h in range(8):
                if cur_sp == 'A':
                    zc = model.predAB(zc, ood_am_t[:, h]).detach()
                    sp_v = 'B'
                else:
                    zc = model.predBA(zc, ood_am_t[:, h]).detach()
                    sp_v = 'A'
                tgt_cls = np.stack(np.unravel_index(ood_s[:, h + 1], (3, 3, 3, 3)), axis=-1)
                cross_r.append(readout_from_z(EncShim(model, sp_v, True), zc, tgt_cls, probes[(sp_v, True)])['exact'])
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
        ev[v] = dict(z_ex=round(ev_z['exact'], 4), z_clean_ex=round(ev_z_clean['exact'], 4),
                     z_off_r2=ev_z['off_r2'], self_p_ex=round(ev_sp['exact'], 4), cross_p_ex=round(ev_cp['exact'], 4),
                     self_roll8=round(self_r[-1], 4), self_roll_mean=round(float(np.mean(self_r)), 4),
                     cross_roll8=round(cross_r[-1], 4), cross_roll_mean=round(float(np.mean(cross_r)), 4),
                     dec_r2=round(dec_r2, 4), sens_sel_diag=round(sel_diag, 4))

    avg = {k_: round(0.5 * (ev['A'][k_] + ev['B'][k_]), 4) for k_ in ev['A']}
    return dict(job=job, mode=mode, seed=seed, l=l, bg1=bg1, bg2=bg2, T1=T1, T2=T2, lr=lr, ema=ema,
                avg=avg, viewA=ev['A'], viewB=ev['B'], wall_s=round(time.time() - t0, 1))


def _worker(job):
    try:
        torch.cuda.init()
        return run_purifier_job(job)
    except Exception:
        import traceback
        return dict(error=traceback.format_exc(), job=job)


def job_key(j):
    return json.dumps(j, sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='smoke')
    ap.add_argument('--out', default='results/first_principles/pur_smoke.json')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    jobs = []
    if args.stage == 'smoke':
        for bg2 in [0.5, 1.0]:
            for mode in ['cross_nonlin', 'cross_linear', 'self_nonlin', 'freeze_only']:
                jobs.append(dict(mode=mode, bg2=bg2, T1=3000, T2=3000, seed=0))
    elif args.stage == 's1_purifier':
        for bg2 in [0.5, 1.0, 2.0]:
            for mode in ['cross_nonlin', 'cross_linear', 'self_nonlin', 'freeze_only']:
                for seed in range(4):
                    jobs.append(dict(mode=mode, bg2=bg2, T1=3000, T2=4000, seed=seed))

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
                print(f'[{i}/{len(todo)}] {r["mode"]:14s} bg={r["bg2"]} s={r["seed"]} z={a["z_ex"]:.3f} zCln={a["z_clean_ex"]:.3f} '
                      f'xP={a["cross_p_ex"]:.3f} sP={a["self_p_ex"]:.3f} xR8={a["cross_roll8"]:.3f} sR8={a["self_roll8"]:.3f} '
                      f'sel={a["sens_sel_diag"]:.3f} decR2={a["dec_r2"]:.3f} ({r["wall_s"]}s)', flush=True)
            rows.append(r)
            out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
