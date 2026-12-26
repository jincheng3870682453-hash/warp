"""Mathematical skeleton lab: Min-of-K mode-seeking regression + complex torus (unit-modulus) projection.

Plain-language goals:
1) Pure MSE's optimum is the conditional MEAN (mode-averaging -> midpoints between discrete states).
   Min-of-K WTA regression targets MODES instead of midpoints, with NO negative-pair repulsion.
2) Unit-modulus (complex phasor / torus) projection prevents radial shrinkage over long rollouts,
   while still ALLOWING discrete clusters on the circle (unlike Gaussian/whitening priors).
3) Test-time candidate selection NEVER uses ground truth: uses a learned confidence scorer or fixed c0.
   'oracle' selection is reported ONLY as a diagnostic ceiling.

Two benches:
- 'gate': single-frame / multi-lag gate world (8 discrete modes, full-power smooth+spike decoy).
- 'slots': 4-factor Z_3 world, strict per-slot probe readout (no joint-probe cheating), OOD 8-step mental rollout.
"""
import argparse
import copy
import itertools
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'research'))

from mode_gate_phase_transition import build_gate_world
from youth_palace_lab import (
    K as SLOTS_K, N_STATE, build_splits, build_walk_windows, make_probe_bundle,
    eval_model, SlotLinearEncoder, obs_from_sid, predictive_infonce, vicreg_loss,
)


def to_torus(z, eps=1e-6):
    """Project last dim (even L) onto product of unit circles: each pair (re,im) scaled to modulus 1."""
    L = z.shape[-1]
    assert L % 2 == 0, 'torus projection requires even latent dim'
    c = torch.complex(z[..., 0::2].contiguous(), z[..., 1::2].contiguous())
    c = c / c.abs().clamp_min(eps)
    return torch.view_as_real(c).reshape(*z.shape).to(z.dtype)


# ------------------------- GATE BENCH -------------------------

GATE_WORLDS = {}


def get_gate_world(beta, ws):
    key = (float(beta), int(ws))
    if key not in GATE_WORLDS:
        GATE_WORLDS[key] = build_gate_world('cuda', beta=float(beta), seed=int(ws))
    return GATE_WORLDS[key]


class GateEnc(nn.Module):
    def __init__(self, in_dim, hid=256, dz=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, dz))

    def forward(self, x):
        return self.net(x)


class GateCandPred(nn.Module):
    """Predicts C candidate vectors of dim dz from z (B, dz)."""
    def __init__(self, dz, C, hid=256):
        super().__init__()
        self.C, self.dz = C, dz
        self.net = nn.Sequential(nn.Linear(dz, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, C * dz))
        nn.init.normal_(self.net[-1].weight, std=0.02)
        with torch.no_grad():
            b = torch.randn(C, dz) * 0.5
            self.net[-1].bias.copy_(b.reshape(-1))

    def forward(self, z):
        # (B, C*dz) -> (C, B, dz)
        return self.net(z).view(len(z), self.C, self.dz).permute(1, 0, 2).contiguous()


def run_gate_job(job, device='cuda'):
    t0 = time.time()
    seed = int(job.get('seed', 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    beta = float(job.get('beta', 0.05))
    ws = int(job.get('ws', 777))
    w = get_gate_world(beta, ws)
    x_all = (w['base_x'] + w['eps'] + w['spikes']).float().to(device).contiguous()
    offsets = tuple(int(v) for v in job.get('offsets', (0,)))  # input offsets relative to t (negative = past)
    dz = int(job.get('dz', 32))
    K = int(job.get('K', 1))
    circle = bool(job.get('circle', False))
    hor = int(job.get('hor', 1))
    tw = int(job.get('tw', 1))
    rho = float(job.get('rho', 0.85))
    ema = float(job.get('ema', 0.99))
    lr = float(job.get('lr', 1.5e-3))
    T = int(job.get('T', 4000))
    bs = int(job.get('bs', 128))
    soft_tau0 = float(job.get('soft_tau0', 0.0))  # if >0 use annealed soft-min weights -> hard min
    soft_tau1 = float(job.get('soft_tau1', 0.002))
    score_w = float(job.get('score_w', 0.3))
    w_vic = float(job.get('w_vic', 0.0))

    in_dim = len(offsets) * x_all.shape[1]
    enc = GateEnc(in_dim, hid=256, dz=dz).to(device)
    tenc = copy.deepcopy(enc).to(device)
    for p in tenc.parameters():
        p.requires_grad_(False)
    pred = GateCandPred(dz, K, hid=256).to(device)
    scorer = nn.Sequential(nn.Linear(2 * dz, 64), nn.SiLU(), nn.Linear(64, 1)).to(device) if K > 1 else None

    params = list(enc.parameters()) + list(pred.parameters())
    if scorer is not None:
        params += list(scorer.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    min_off = min(offsets)
    max_future = hor + (tw - 1)
    lo, hi = -min_off + 10, 75000 - max_future

    # Precompute target smoothing weights
    if tw > 1:
        wts = torch.tensor([rho ** j for j in range(tw)], dtype=torch.float32, device=device)
        wts = wts / wts.sum()

    win_counts = torch.zeros(K, device=device)
    n_win = 0

    for step in range(1, T + 1):
        idx = torch.randint(lo, hi, (bs,), device=device)
        xin = torch.cat([x_all[idx + off] for off in offsets], dim=1)
        z = enc(xin)
        zp = to_torus(z) if circle else z
        with torch.no_grad():
            if tw == 1:
                tgt = tenc(x_all[idx + hor])
            else:
                acc = 0.0
                for j in range(tw):
                    acc = acc + wts[j] * tenc(x_all[idx + hor - j])
                tgt = acc
            zt = to_torus(tgt) if circle else tgt

        cands = pred(zp)  # (C, B, dz)
        if circle:
            cands = to_torus(cands.reshape(K * bs, dz)).view(K, bs, dz)
        # d shape (B, C)
        d = (cands - zt.unsqueeze(0)).pow(2).mean(dim=-1).permute(1, 0).contiguous()  # (B, C)
        with torch.no_grad():
            if soft_tau0 > 0:
                frac = min(1.0, step / max(1.0, 0.4 * T))
                tau = soft_tau0 + (soft_tau1 - soft_tau0) * frac
                assign_w = torch.softmax(-d / max(tau, 1e-6), dim=1)
            else:
                hard = d.argmin(dim=1)
                assign_w = F.one_hot(hard, num_classes=K).float()
            win_counts += F.one_hot(assign_w.argmax(1), num_classes=K).float().sum(0)
            n_win += bs
        pred_loss = (assign_w * d).sum(1).mean()
        loss = pred_loss
        if scorer is not None and score_w > 0:
            z_exp = z.unsqueeze(1).expand(bs, K, dz).reshape(bs * K, dz)
            c_flat = cands.permute(1, 0, 2).reshape(bs * K, dz)
            s_pred = scorer(torch.cat([z_exp, c_flat], dim=-1)).view(bs, K)
            s_tgt = d.detach().mean(1, keepdim=True) - d.detach()
            loss = loss + score_w * F.mse_loss(s_pred, s_tgt)
        if w_vic > 0:
            loss = loss + w_vic * vicreg_loss(z)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p, tp in zip(enc.parameters(), tenc.parameters()):
                tp.mul_(ema).add_(p, alpha=1.0 - ema)

    # Evaluation
    model_eval = True
    enc.eval(); tenc.eval()
    pos = torch.linspace(55000, 62000, 2048, device=device).long()
    with torch.no_grad():
        Z = []
        for i in range(0, len(pos), 512):
            sub = pos[i:i + 512]
            xin = torch.cat([x_all[sub + off] for off in offsets], dim=1)
            z = enc(xin)
            Z.append(to_torus(z) if circle else z.float())
        Z = torch.cat(Z, 0)
    Zc = Z - Z.mean(0, keepdim=True)
    A = torch.cat([Zc[:1024], torch.ones(1024, 1, device=device)], 1)
    B = torch.cat([Zc[1024:], torch.ones(1024, 1, device=device)], 1)
    reg = torch.eye(dz + 1, device=device) * 5.0
    reg[-1, -1] = 0.0
    M_y = w['M'][pos]
    oh = F.one_hot(M_y, 8).float()
    Wm = torch.linalg.solve(A.T @ A + reg, A.T @ (oh[:1024] - oh[:1024].mean(0)))
    lin_M = float(((B @ Wm).argmax(-1) == M_y[1024:]).float().mean())
    km = KMeans(n_clusters=8, n_init=4, random_state=0).fit_predict(Zc.cpu().numpy())
    ari = float(adjusted_rand_score(M_y.cpu().numpy(), km))
    sv = torch.linalg.svdvals(Zc)
    p = sv.pow(2); p = p / p.sum().clamp_min(1e-12)
    erank = float(torch.exp(-(p * (p + 1e-12).log()).sum()))
    z_std = float(Zc.std(0).mean())
    # Tightness: 1 - within_cluster_variance / total_variance (higher = tighter crystals)
    within = 0.0
    for c in np.unique(km):
        zc = Zc[torch.as_tensor(km == c, device=device)]
        within += float((zc - zc.mean(0, keepdim=True)).pow(2).sum())
    total = float(Zc.pow(2).sum())
    tight = 1.0 - within / max(total, 1e-12)

    # Candidate test-time selection quality (never uses target to pick for score/c0)
    pe = torch.linspace(70000, 72000, 1024, device=device).long()
    with torch.no_grad():
        xin = torch.cat([x_all[pe + off] for off in offsets], dim=1)
        z = enc(xin)
        zp = to_torus(z) if circle else z
        tgt = to_torus(tenc(x_all[pe + hor])) if circle else tenc(x_all[pe + hor])
        cands = pred(zp)
        if circle:
            cands = to_torus(cands.reshape(K * len(pe), dz)).view(K, len(pe), dz)
        d = (cands - tgt.unsqueeze(0)).pow(2).mean(dim=-1).permute(1, 0)  # (B,C)
        if K > 1:
            z_exp = z.unsqueeze(1).expand(-1, K, -1).reshape(-1, dz)
            c_flat = cands.permute(1, 0, 2).reshape(-1, dz)
            s_pred = scorer(torch.cat([z_exp, c_flat], -1)).view(len(pe), K)
            sel_score = s_pred.argmax(1)
        else:
            sel_score = torch.zeros(len(pe), dtype=torch.long, device=device)
        sel_oracle = d.argmin(1)
        # Cosine similarity between chosen candidate and target (flattened)
        def cos_of(picked):
            p = torch.gather(cands, 0, picked.view(1, -1, 1).expand(1, -1, dz))[0]
            return float(F.cosine_similarity(p.float(), tgt.float(), dim=-1).mean())
        cos_score = cos_of(sel_score)
        cos_oracle = cos_of(sel_oracle)
        cos_c0 = cos_of(torch.zeros_like(sel_score))
        cos_mean = float(F.cosine_similarity(cands.mean(0).float(), tgt.float(), dim=-1).mean())
        share = torch.bincount(sel_score, minlength=K).float().max().item() / len(pe)

    out = dict(bench='gate', beta=beta, ws=ws, K=K, circle=circle, hor=hor, tw=tw, rho=rho,
               soft_tau0=soft_tau0, w_vic=w_vic, offsets=list(offsets), seed=seed, T=T, dz=dz, ema=ema,
               lin_M=round(lin_M, 4), km_ari=round(ari, 4), tight=round(tight, 4), erank=round(erank, 2),
               z_std=round(z_std, 4), cos_score=round(cos_score, 4), cos_c0=round(cos_c0, 4),
               cos_mean=round(cos_mean, 4), cos_oracle_diag=round(cos_oracle, 4),
               sel_top_share=round(share, 3), win_top_share=round(float(win_counts.max().item() / max(n_win, 1)), 3),
               wall_s=round(time.time() - t0, 1))
    return out


# ------------------------- SLOTS BENCH -------------------------

class SlotCandPredictorV2(nn.Module):
    """C candidate slot-bilinear operators; each slot i predicts C candidate vectors."""
    def __init__(self, k, l, C):
        super().__init__()
        self.k, self.l, self.C, self.num_actions = k, l, C, k
        self.base = nn.Parameter(torch.eye(l).view(1, 1, l, l).repeat(C, k, 1, 1))
        self.effects = nn.Parameter(torch.zeros(C, k, k, l, l))
        self.offsets = nn.Parameter(torch.zeros(C, k, k, l))
        with torch.no_grad():
            for c in range(C):
                self.base[c] += torch.randn(k, l, l) * 0.08 + 0.05 * (c - (C - 1) / 2.0) * torch.eye(l)
                self.offsets[c] = torch.randn(k, k, l) * 0.05

    def forward_all(self, z, a):
        # base: (C, k_slot, m_out, l_in); returns (C, B, k, l)
        b_out = torch.einsum('bkl,ckml->cbkm', z, self.base)
        per_a = torch.einsum('bkl,ckjml->cbkjm', z, self.effects)
        off = self.offsets.unsqueeze(1)  # (C,1,k,j,l)
        return b_out + ((per_a + off) * a[None, :, None, :, None]).sum(dim=3)


class SlotSkelAdapter(nn.Module):
    """Wraps encoder + multi-candidate predictor into the interface expected by youth_palace_lab.eval_model."""
    def __init__(self, k, l, C, circle, ema, sel_mode='score'):
        super().__init__()
        self.k, self.l, self.C, self.circle, self.ema = k, l, C, circle, ema
        self.enc = SlotLinearEncoder(k, k * N_STATE, l)
        self.target_enc = copy.deepcopy(self.enc)
        for p in self.target_enc.parameters():
            p.requires_grad_(False)
        self.cpred = SlotCandPredictorV2(k, l, C)
        self.scorer = nn.Sequential(nn.Linear(2 * l, 64), nn.SiLU(), nn.Linear(64, 1)) if C > 1 else None
        self.pred_kind = 'mono_mlp'  # prevents eval_model from accessing slot_bilinear effects tensor shape
        self.sel_mode = sel_mode

    def encode(self, x, target=False):
        z = (self.target_enc if target else self.enc)(x)
        return to_torus(z) if self.circle else z

    def all_cands(self, z, a):
        c = self.cpred.forward_all(z, a)  # (C,B,k,l)
        if self.circle:
            c = to_torus(c.reshape(-1, self.l)).view(self.C, len(z), self.k, self.l)
        return c

    def pick_cand_idx(self, z, c_all):
        # z: (B,k,l), c_all: (C,B,k,l)
        if self.C == 1:
            return torch.zeros(z.shape[:2], dtype=torch.long, device=z.device)
        if self.sel_mode == 'c0':
            return torch.zeros(z.shape[:2], dtype=torch.long, device=z.device)
        # learned scorer per slot: score from [z_slot, cand_slot]
        B = len(z)
        z_exp = z.unsqueeze(0).expand(self.C, -1, -1, -1)  # (C,B,k,l)
        feats = torch.cat([z_exp, c_all], dim=-1).permute(1, 2, 0, 3).reshape(B * self.k, self.C, 2 * self.l)
        sc = self.scorer(feats.reshape(-1, 2 * self.l)).view(B, self.k, self.C)
        return sc.argmax(-1)  # (B,k) slot-wise chosen candidate index

    def forward_cands_loss_terms(self, z, a):
        return self.all_cands(z, a)

    def pred(self, z, a):
        c_all = self.all_cands(z, a)  # (C,B,k,l)
        idx = self.pick_cand_idx(z, c_all)  # (B,k)
        idx_e = idx.t().reshape(self.k, len(z), 1, 1).expand(self.k, len(z), 1, self.l)
        # simpler: gather per slot
        picked = torch.zeros_like(z)
        for i in range(self.k):
            picked[:, i] = c_all[idx[:, i], torch.arange(len(z), device=z.device), i]
        return picked

    @torch.no_grad()
    def ema_update(self):
        for p, tp in zip(self.enc.parameters(), self.target_enc.parameters()):
            tp.mul_(self.ema).add_(p, alpha=1.0 - self.ema)


def run_slots_job(job, device='cuda'):
    t0 = time.time()
    seed = int(job.get('seed', 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    K = SLOTS_K
    l = int(job.get('l', 8))
    C = int(job.get('K', 1))
    circle = bool(job.get('circle', False))
    sel_mode = job.get('sel_mode', 'score')
    train_h = int(job.get('train_h', 1))
    n_train = int(job.get('n_train', 64))
    T = int(job.get('T', 2500))
    bs = 128
    lr = float(job.get('lr', 2e-3))
    ema = float(job.get('ema', 0.99))
    w_nce = float(job.get('w_nce', 0.0))
    w_vic = float(job.get('w_vic', 0.0))
    score_w = float(job.get('score_w', 0.3))
    soft_tau0 = float(job.get('soft_tau0', 0.0))
    soft_tau1 = float(job.get('soft_tau1', 0.002))

    q, train_rows, train_pid, train_data, test_data = build_splits(n_train, job.get('q_seed', 991), job.get('split_seed', 123))
    max_H = max(8, train_h)
    s_tr_w, a_tr_w, am_tr_w = build_walk_windows(train_pid, job.get('n_windows', 8192), max_H, seed + 500)
    ood_roll = dict(zip(['s_seq', 'a_id', 'a_mat'],
                       build_walk_windows(train_pid, job.get('n_ood', 512), 8, seed + 900, only_unseen=True)))
    xw = torch.as_tensor(obs_from_sid(s_tr_w.reshape(-1), q).reshape(len(s_tr_w), max_H + 1, -1), device=device)
    aw = torch.as_tensor(am_tr_w, device=device)

    model = SlotSkelAdapter(K, l, C, circle, ema, sel_mode=sel_mode).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed + 77)
    model.train()

    win_top = torch.zeros(C, device=device)
    n_w = 0

    for step in range(1, T + 1):
        idx = torch.randint(0, len(xw), (bs,), device=device)
        z = model.encode(xw[idx, 0])
        losses = []
        for h in range(train_h):
            a_t = aw[idx, h]
            c_all = model.all_cands(z, a_t)  # (C,B,k,l)
            with torch.no_grad():
                zt = model.encode(xw[idx, h + 1], target=True)
            d = (c_all - zt.unsqueeze(0)).pow(2).mean(-1).permute(1, 2, 0)  # (B,k,C)
            with torch.no_grad():
                if soft_tau0 > 0:
                    frac = min(1.0, step / max(1.0, 0.4 * T))
                    tau = soft_tau0 + (soft_tau1 - soft_tau0) * frac
                    aw_w = torch.softmax(-d / max(tau, 1e-6), dim=-1)
                else:
                    aw_w = F.one_hot(d.argmin(-1), num_classes=C).float()
            slot_pred_loss = (aw_w * d).sum(-1).mean()
            l_loss = slot_pred_loss
            if C > 1 and score_w > 0 and model.scorer is not None:
                z_exp = z.unsqueeze(0).expand(C, -1, -1, -1).permute(1, 2, 0, 3).reshape(-1, l)
                c_flat = c_all.permute(1, 2, 0, 3).reshape(-1, l)
                s_pred = model.scorer(torch.cat([z_exp, c_flat], -1)).view(bs, K, C)
                s_tgt = d.detach().mean(-1, keepdim=True) - d.detach()
                l_loss = l_loss + score_w * F.mse_loss(s_pred, s_tgt)
            losses.append(l_loss)
            with torch.no_grad():
                # next latent for chaining: deployable selection (never uses zt)
                z = model.pred(z, a_t).detach()
        pred_loss = sum(losses) / len(losses)
        loss = pred_loss
        if w_nce > 0:
            with torch.no_grad():
                zt1 = model.encode(xw[idx, 1], target=True)
            # apply NCE on deployable 1-step prediction
            loss = loss + w_nce * predictive_infonce(model.pred(model.encode(xw[idx, 0]), aw[idx, 0]),
                                                    zt1, tau=0.05, soft=False)
        if w_vic > 0:
            z0 = model.encode(xw[idx, 0])
            loss = loss + w_vic * vicreg_loss(z0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.ema_update()

    model.eval()
    pb = make_probe_bundle(model, train_data)
    ev = eval_model(model, test_data, q, ood_roll, pb, max_roll=8)
    ev = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev.items() if k != 'diag_action_share'}
    # scale diagnostics on test latents (detect radial shrinkage of MSE)
    with torch.no_grad():
        zt = model.encode(torch.as_tensor(test_data['x'], device=device))
        zstd = float(zt.std(0).mean())
    out = dict(bench='slots', K_cand=C, circle=circle, sel_mode=sel_mode, train_h=train_h, n_train=n_train,
               l=l, w_nce=w_nce, w_vic=w_vic, soft_tau0=soft_tau0, seed=seed, T=T, l_rot=l,
               z_exact=round(ev['z_exact'], 4), p_exact=round(ev['p_exact'], 4), p_spec=round(ev['p_spec'], 4),
               z_diag_r2=round(ev['z_diag_r2'], 4), p_diag_r2=round(ev['p_diag_r2'], 4),
               p_per_factor=[round(x, 4) for x in ev['p_per_factor']], erank=ev['erank'],
               r1=ev['roll_exact'][0], r4=ev['roll_exact'][3], r8=ev['roll_exact'][7],
               roll_exact=ev['roll_exact'], z_std=round(zstd, 4), wall_s=round(time.time() - t0, 1))
    return out


def _worker(payload):
    bench, job = payload
    torch.cuda.init()
    try:
        if bench == 'gate':
            r = run_gate_job(job)
        else:
            r = run_slots_job(job)
        r['job_cfg'] = job
        return r
    except Exception as e:
        import traceback
        return dict(error=traceback.format_exc(), job_cfg=job, bench=bench)


def job_key(bench, job):
    return bench + '|' + json.dumps(job, sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='smoke')
    ap.add_argument('--out', default='results/first_principles/skel_smoke.json')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    jobs = []
    if args.stage == 'smoke':
        for cfg in [
            dict(K=1, circle=False), dict(K=4, circle=False), dict(K=1, circle=True), dict(K=4, circle=True),
        ]:
            jobs.append(('gate', dict(beta=0.05, ws=777, T=2000, seed=0, **cfg)))
        for cfg in [
            dict(K=1, circle=False), dict(K=4, circle=False), dict(K=1, circle=True), dict(K=4, circle=True),
        ]:
            jobs.append(('slots', dict(l=8, n_train=64, T=1500, train_h=1, seed=0, **cfg)))
    elif args.stage == 's1_gate':
        # Pure MSE from scratch on weak-signal decoy worlds: skeleton arms vs baseline
        for beta, ws in [(0.05, 777), (0.03, 4242), (0.02, 4242)]:
            for cfg in [
                dict(K=1, circle=False),
                dict(K=4, circle=False, soft_tau0=0.02, soft_tau1=0.002),
                dict(K=8, circle=False, soft_tau0=0.02, soft_tau1=0.002),
                dict(K=1, circle=True),
                dict(K=4, circle=True, soft_tau0=0.02, soft_tau1=0.002),
                dict(K=8, circle=True, soft_tau0=0.02, soft_tau1=0.002),
            ]:
                for seed in range(4):
                    jobs.append(('gate', dict(beta=beta, ws=ws, T=4000, seed=seed, hor=1, **cfg)))
    elif args.stage == 's1_gate_tw':
        # Skeleton on top of known target-filtering spark: does it improve ARI and reduce drift?
        for beta, ws, tw, rho in [(0.05, 777, 8, 0.85), (0.02, 4242, 8, 0.88)]:
            for cfg in [
                dict(K=1, circle=False),
                dict(K=4, circle=False, soft_tau0=0.02, soft_tau1=0.002),
                dict(K=1, circle=True),
                dict(K=4, circle=True, soft_tau0=0.02, soft_tau1=0.002),
            ]:
                for seed in range(4):
                    jobs.append(('gate', dict(beta=beta, ws=ws, T=12000, seed=seed, hor=6, tw=tw, rho=rho, **cfg)))
    elif args.stage == 's1_slots':
        # Pure MSE room decomposition with skeleton (no contrastive, no VICReg)
        for n_train in [64, 128]:
            for cfg in [
                dict(K=1, circle=False),
                dict(K=4, circle=False, soft_tau0=0.02, soft_tau1=0.002),
                dict(K=1, circle=True),
                dict(K=4, circle=True, soft_tau0=0.02, soft_tau1=0.002),
            ]:
                for train_h in [1, 4]:
                    for seed in range(4):
                        jobs.append(('slots', dict(l=8, n_train=n_train, T=2500, train_h=train_h, seed=seed, **cfg)))
    elif args.stage == 's1_lscan':
        # Pure MSE (no circle, no K, no contrastive, no VICReg): does per-slot width l reduce subspace collision?
        for l in [4, 6, 8, 12, 16]:
            for n_train in [64, 128]:
                for seed in range(3):
                    jobs.append(('slots', dict(l=l, K=1, circle=False, n_train=n_train, T=8000, train_h=1, seed=seed)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    done = {job_key(r['bench'], r['job_cfg']) for r in rows if 'job_cfg' in r}
    todo = [(b, j) for (b, j) in jobs if job_key(b, j) not in done]
    print(f'Stage {args.stage}: total={len(jobs)} todo={len(todo)} workers={args.workers}', flush=True)
    t_start = time.time()
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_worker, todo), 1):
            rows.append(r)
            out_path.write_text(json.dumps(rows, indent=1), encoding='utf-8')
            if 'error' in r:
                print(f'[{i}/{len(todo)}] ERROR: {r["error"][-400:]}', flush=True)
            elif r['bench'] == 'gate':
                print(f'[{args.stage} {i}/{len(todo)}] b={r["beta"]} K={r["K"]} cir={r["circle"]} tw={r["tw"]} T={r["T"]} s={r["seed"]} '
                      f'LM={r["lin_M"]:.3f} ARI={r["km_ari"]:.3f} tight={r["tight"]:.3f} er={r["erank"]:.1f} '
                      f'cosS={r["cos_score"]:.3f} cosC0={r["cos_c0"]:.3f} topW={r["win_top_share"]:.2f} ({r["wall_s"]}s)', flush=True)
            else:
                print(f'[{args.stage} {i}/{len(todo)}] slots N={r["n_train"]} K={r["K_cand"]} cir={r["circle"]} th={r["train_h"]} s={r["seed"]} '
                      f'z={r["z_exact"]:.3f} p={r["p_exact"]:.3f} spec={r["p_spec"]:.3f} r1={r["r1"]:.3f} r8={r["r8"]:.3f} '
                      f'zstd={r["z_std"]:.3f} ({r["wall_s"]}s)', flush=True)
    print(f'Done in {time.time()-t_start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
