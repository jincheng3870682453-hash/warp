"""Two-stage relay (Option A): crystallize local factor modules via self-prediction under local
button wiring, then switch target to cross-view mutual prediction to wash out private decoy background.

Pure MSE + EMA throughout: NO contrastive, NO VICReg/whitening, NO labels for training/adaptation.
Controls share world, seed, batch protocol, optimizer, steps and local-action bottleneck:
  arm='relay_cross'     : Stage1 self-view -> Stage2 cross-view target
  arm='self_continue'   : Stage1 self-view -> Stage2 self-view target (same bg schedule)
  arm='direct_cross'    : Stage1 cross-view -> Stage2 cross-view target (no self-view warm start)
  arm='clean_relay'     : same as relay_cross (label alias reserved for clean comparisons)
Stage-2 mode options: freeze_enc in {False, True}, self_aux weight in {0.0, ...}.

Key protocol improvement vs local_causal_slots.py: background chunk start indices are resampled
FRESHLY at every training step, so a given physical transition sees varying background across steps.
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
    K, N_STATE, BASE_RULES, RULES, ridge_fit, build_walk_windows,
    obs_from_sid, make_q, make_probe_bundle, readout_from_z,
)
from research.control.local_causal_slots import LocalSlotModel, build_slot_world_pairs
from research.control.pure_mse_adapt import theta_prior_vec, fast_predict_slot


class SlotMLPEncoder(nn.Module):
    """Per-slot 2-layer nonlinear encoder with narrow l-dim output bottleneck."""
    def __init__(self, k, obs_dim, l, hidden=64):
        super().__init__()
        self.k, self.l = k, l
        self.nets = nn.ModuleList([
            nn.Sequential(nn.Linear(obs_dim, hidden), nn.SiLU(), nn.Linear(hidden, l))
            for _ in range(k)
        ])

    def forward(self, x):
        return torch.stack([self.nets[i](x) for i in range(self.k)], dim=1)


class DualLocalModel(nn.Module):
    def __init__(self, obs_dim, l=4, ema=0.99, local_action=True, enc_kind='linear'):
        super().__init__()
        from research.control.local_causal_slots import LocalSlotEncoder, LocalSlotPredictor
        self.k, self.l, self.ema = K, l, ema
        EncCls = LocalSlotEncoder if enc_kind == 'linear' else SlotMLPEncoder
        self.encA = EncCls(K, obs_dim, l)
        self.tencA = EncCls(K, obs_dim, l)
        self.tencA.load_state_dict(self.encA.state_dict())
        self.encB = EncCls(K, obs_dim, l)
        self.tencB = EncCls(K, obs_dim, l)
        self.tencB.load_state_dict(self.encB.state_dict())
        for p in list(self.tencA.parameters()) + list(self.tencB.parameters()):
            p.requires_grad_(False)
        self.predA = LocalSlotPredictor(K, l, local_action=local_action)  # also used for B self
        self.predB = LocalSlotPredictor(K, l, local_action=local_action)
        self.predAB = LocalSlotPredictor(K, l, local_action=local_action)
        self.predBA = LocalSlotPredictor(K, l, local_action=local_action)

    def encode(self, x, view, target=False):
        if view == 'A':
            return (self.tencA if target else self.encA)(x)
        return (self.tencB if target else self.encB)(x)

    @torch.no_grad()
    def ema_update(self):
        for enc, tenc in ((self.encA, self.tencA), (self.encB, self.tencB)):
            for p, tp in zip(enc.parameters(), tenc.parameters()):
                tp.mul_(self.ema).add_(p, alpha=1.0 - self.ema)

    def cross_predict(self, z_src, a, src_view):
        if src_view == 'A':
            return self.predAB(z_src, a)
        return self.predBA(z_src, a)

    def self_predict(self, z_src, a, src_view):
        if src_view == 'A':
            return self.predA(z_src, a)
        return self.predB(z_src, a)


class EncShim:
    def __init__(self, model, view, target=False):
        self.model, self.view, self.target = model, view, target
        self.l = model.l

    def encode(self, x, target=False):
        return self.model.encode(x, self.view, target or self.target)

    def parameters(self):
        return (self.model.tencA if self.target else self.model.encA).parameters() if self.view == 'A' else (self.model.tencB if self.target else self.model.encB).parameters()


def set_lr_for_stage2(model, lr, freeze_enc=False, freeze_pred=False):
    for p in model.parameters():
        p.requires_grad_(True)
    for p in list(model.tencA.parameters()) + list(model.tencB.parameters()):
        p.requires_grad_(False)
    if freeze_enc:
        for p in list(model.encA.parameters()) + list(model.encB.parameters()):
            p.requires_grad_(False)
    if freeze_pred:
        for p in list(model.predA.parameters()) + list(model.predB.parameters()) + list(model.predAB.parameters()) + list(model.predBA.parameters()):
            p.requires_grad_(False)
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)


def evaluate_relay(model, data_ctx, job):
    device = next(model.parameters()).device
    model.eval()
    out = {}
    idx_ev, xA_ev, xB_ev, xAn_ev, xBn_ev = data_ctx['te_pack']
    s_ev, y_ev, gA_ev, gB_ev = data_ctx['te_labels']
    # Probe bundles fitted on clean TRAIN-pool states for each view's target encoder (and student encoder)
    probes = {}
    for view in ('A', 'B'):
        for tgt_flag in (True, False):
            shim = EncShim(model, view, target=tgt_flag)
            tr_x = data_ctx['probe_clean_x'][view].cpu().numpy()
            pb = make_probe_bundle(shim, dict(x=tr_x, s=data_ctx['probe_clean_s']))
            probes[(view, tgt_flag)] = (shim, pb)

    for view in ('A', 'B'):
        other = 'B' if view == 'A' else 'A'
        x_ev = xA_ev if view == 'A' else xB_ev
        xn_ev = xAn_ev if view == 'A' else xBn_ev
        g_ev = gA_ev if view == 'A' else gB_ev
        shim, pb_cur = probes[(view, False)]
        _, pb_tgt_other = probes[(other, True)]
        _, pb_tgt_self = probes[(view, True)]

        with torch.no_grad():
            z_cur = model.encode(x_ev, view, target=False)
            ev_z = readout_from_z(shim, z_cur, s_ev, pb_cur)
            # Self 1-step prediction evaluated on SELF target probes
            z_self_hat = model.self_predict(z_cur, data_ctx['te_a'], view)
            ev_self_p = readout_from_z(shim, z_self_hat, y_ev, pb_tgt_self)
            # Cross 1-step prediction evaluated on OTHER view's target probes
            z_cross_hat = model.cross_predict(z_cur, data_ctx['te_a'], view)
            ev_cross_p = readout_from_z(EncShim(model, other, target=True), z_cross_hat, y_ev, pb_tgt_other)

            # 8-step open-loop mental rollout: self-rollout with self predictor (self probes on self view),
            # cross-chain rollout with cross predictor (other target probes on other view)
            ood_x0 = data_ctx['ood_x0'][view]
            ood_am = data_ctx['ood_am']
            ood_s = data_ctx['ood_s']
            # self rollout
            zr = model.encode(ood_x0, view, target=False)
            self_roll = []
            cross_roll = []
            for h in range(8):
                zr = model.self_predict(zr, ood_am[:, h], view).detach()
                tgt_cls = np.stack(np.unravel_index(ood_s[:, h + 1], (3, 3, 3, 3)), axis=-1)
                self_roll.append(round(readout_from_z(shim, zr, tgt_cls, pb_tgt_self)['exact'], 4))
            # Alternating cross-view ping-pong rollout: A -> B -> A -> ... (each hop predicted in the correct target view space)
            cur_space = view
            zrc = model.encode(ood_x0, view, target=False)
            alt_roll = []
            for h in range(8):
                nxt_space = 'B' if cur_space == 'A' else 'A'
                if cur_space == 'A':
                    zrc = model.cross_predict(zrc, ood_am[:, h], 'A').detach()
                    _, pb_sp = probes[('B', True)]
                    sp_shim = EncShim(model, 'B', target=True)
                else:
                    zrc = model.cross_predict(zrc, ood_am[:, h], 'B').detach()
                    _, pb_sp = probes[('A', True)]
                    sp_shim = EncShim(model, 'A', target=True)
                tgt_cls = np.stack(np.unravel_index(ood_s[:, h + 1], (3, 3, 3, 3)), axis=-1)
                alt_roll.append(round(readout_from_z(sp_shim, zrc, tgt_cls, pb_sp)['exact'], 4))
                cur_space = nxt_space

        # Decoy leakage R2 into student encoder latents (fit on half of eval set, test on other half)
        zf = z_cur.reshape(len(z_cur), -1).cpu().numpy()
        half = len(zf) // 2
        Wg = ridge_fit(zf[:half], g_ev[:half])
        pg = np.concatenate([zf[half:], np.ones((len(zf) - half, 1))], 1) @ Wg
        gt = g_ev[half:]
        dec_r2 = float(1 - ((pg - gt) ** 2).sum() / max(((gt - gt.mean(0)) ** 2).sum(), 1e-12))
        with torch.no_grad():
            zt_cur = model.encode(x_ev, view, target=True).cpu().numpy().reshape(len(z_cur), -1).astype(np.float64)
        Wgt = ridge_fit(zt_cur[:half], g_ev[:half])
        pgt = np.concatenate([zt_cur[half:], np.ones((len(zt_cur) - half, 1))], 1) @ Wgt
        dec_r2_target = float(1 - ((pgt - gt) ** 2).sum() / max(((gt - gt.mean(0)) ** 2).sum(), 1e-12))

        # Counterfactual single-factor intervention sensitivity (probe-free, clean signal inputs)
        sens = np.zeros((K, K))
        s_base = data_ctx['cf_s_base']
        for j in range(K):
            s_mod = s_base.copy()
            s_mod[:, j] = (s_mod[:, j] + 1) % 3
            x0 = torch.as_tensor(obs_from_sid(np.ravel_multi_index(s_base.T, (3, 3, 3, 3)), data_ctx['qs'][view]),
                                dtype=torch.float32, device=device)
            x1 = torch.as_tensor(obs_from_sid(np.ravel_multi_index(s_mod.T, (3, 3, 3, 3)), data_ctx['qs'][view]),
                                dtype=torch.float32, device=device)
            with torch.no_grad():
                sens[:, j] = (model.encode(x1, view) - model.encode(x0, view)).pow(2).sum(-1).sqrt().mean(0).cpu().numpy()
        # Use diagonal slot j == factor j if aligned; measure BOTH raw diagonal and best-matched selectivity
        sel_diag = float(np.mean([sens[i, i] ** 2 / max((sens[i] ** 2).sum(), 1e-12) for i in range(K)]))
        sel_off = float(np.mean([sens[i, j] for i in range(K) for j in range(K) if i != j]) / max(float(np.mean(np.diag(sens))), 1e-12))

        out[view] = dict(
            z_ex=round(ev_z['exact'], 4), z_diag_r2=ev_z['diag_r2'], z_off_r2=ev_z['off_r2'],
            self_p_ex=round(ev_self_p['exact'], 4), cross_p_ex=round(ev_cross_p['exact'], 4),
            self_roll8=round(self_roll[-1], 4), self_roll_mean=round(float(np.mean(self_roll)), 4),
            cross_roll8=round(alt_roll[-1], 4), cross_roll_mean=round(float(np.mean(alt_roll)), 4),
            dec_r2=round(dec_r2, 4), dec_r2_target=round(dec_r2_target, 4),
            sens_sel_diag=round(sel_diag, 4), sens_off_ratio=round(sel_off, 4),
        )
    return out


def run_relay_job(job, device='cuda'):
    t0 = time.time()
    seed = int(job.get('seed', 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    l = int(job.get('l', 4))
    T1 = int(job.get('T1', 3000))
    T2 = int(job.get('T2', 3000))
    lr = float(job.get('lr', 2e-3))
    ema = float(job.get('ema', 0.99))
    bg1 = float(job.get('bg1', 0.0))
    bg2 = float(job.get('bg2', 1.0))
    arm = job.get('arm', 'relay_cross')
    freeze_enc = bool(job.get('freeze_enc', False))
    self_aux = float(job.get('self_aux', 0.0))
    n_train = int(job.get('n_train', 64))
    max_H = 8
    d_bg = 8
    obs_dim = 12

    # Two independent orthogonal signal projections and two independent decoy projections/streams
    QA = make_q(991)
    QB = make_q(2027)
    S, A, Y = build_slot_world_pairs(BASE_RULES)
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(S))
    test_idx, pool_idx = perm[:400], perm[400:]

    # Greedy local pair coverage for train rows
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
    train_pids = set()
    for r in train_idx:
        sid = int(np.ravel_multi_index(tuple(S[r]), (3, 3, 3, 3)))
        aid = int(np.ravel_multi_index(tuple(A[r]), (2, 2, 2, 2)))
        train_pids.add(sid * 16 + aid)

    s_w, a_w, am_w = build_walk_windows(train_pids, 8192, max_H, seed + 500)
    # Clean signal windows: (Nwin, 9, obs_dim) for view A and B
    xw_sigA = torch.as_tensor(obs_from_sid(s_w.reshape(-1), QA).reshape(len(s_w), max_H + 1, -1), dtype=torch.float32, device=device)
    xw_sigB = torch.as_tensor(obs_from_sid(s_w.reshape(-1), QB).reshape(len(s_w), max_H + 1, -1), dtype=torch.float32, device=device)
    aw_t = torch.as_tensor(am_w, dtype=torch.float32, device=device)

    # Long stationary AR(1) background streams for A and B (independent noise and projections)
    n_bg = 40000
    rng_bgA = np.random.default_rng(4242)
    rng_bgB = np.random.default_rng(8888)
    rho = float(job.get('rho', 0.96))
    def make_ar(rng_bg):
        g = np.zeros((n_bg, d_bg), dtype=np.float32)
        cur = rng_bg.normal(0, 1, d_bg)
        for t in range(n_bg):
            g[t] = cur
            cur = rho * cur + math.sqrt(1 - rho ** 2) * rng_bg.normal(0, 1, d_bg)
        return (g - g.mean(0)) / (g.std(0) + 1e-6)
    gA_arr = make_ar(rng_bgA)
    gB_arr = make_ar(rng_bgB)
    WA = torch.as_tensor(rng_bgA.normal(0, 1 / math.sqrt(d_bg), (d_bg, obs_dim)).astype(np.float32), device=device)
    WB = torch.as_tensor(rng_bgB.normal(0, 1 / math.sqrt(d_bg), (d_bg, obs_dim)).astype(np.float32), device=device)
    gA_all = torch.as_tensor(gA_arr, device=device) @ WA
    gB_all = torch.as_tensor(gB_arr, device=device) @ WB

    enc_kind = job.get('enc_kind', 'linear')
    model = DualLocalModel(obs_dim, l=l, ema=ema, local_action=True, enc_kind=enc_kind).to(device)

    def train_phase(T, phase_bg, target_mode, phase_freeze_enc=False, lr_phase=lr):
        opt = set_lr_for_stage2(model, lr_phase, freeze_enc=phase_freeze_enc)
        model.train()
        bs = 128
        for step in range(1, T + 1):
            idx = torch.randint(0, len(xw_sigA), (bs,), device=device)
            # Fresh random background offset per sample per step (smooth along h via offset+h)
            boff = torch.randint(0, n_bg - max_H - 5, (bs, 1), device=device)
            hoff = torch.arange(max_H + 1, device=device)[None, :]
            bgA_seq = gA_all[boff + hoff]
            bgB_seq = gB_all[boff + hoff]
            xA_seq = xw_sigA[idx] + phase_bg * bgA_seq
            xB_seq = xw_sigB[idx] + phase_bg * bgB_seq
            a1 = aw_t[idx, 0]
            zA0 = model.encode(xA_seq[:, 0], 'A')
            zB0 = model.encode(xB_seq[:, 0], 'B')
            with torch.no_grad():
                tA1 = model.encode(xA_seq[:, 1], 'A', target=True)
                tB1 = model.encode(xB_seq[:, 1], 'B', target=True)
            loss = 0.0
            if target_mode in ('self', 'mixed'):
                loss = loss + F.mse_loss(model.self_predict(zA0, a1, 'A'), tA1) + F.mse_loss(model.self_predict(zB0, a1, 'B'), tB1)
            if target_mode in ('cross', 'mixed'):
                loss = loss + F.mse_loss(model.cross_predict(zA0, a1, 'A'), tB1) + F.mse_loss(model.cross_predict(zB0, a1, 'B'), tA1)
            if self_aux and target_mode == 'cross':
                loss = loss + self_aux * (F.mse_loss(model.self_predict(zA0, a1, 'A'), tA1) + F.mse_loss(model.self_predict(zB0, a1, 'B'), tB1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            model.ema_update()
        return float(loss.detach().cpu())

    # Arm schedules
    if arm == 'relay_cross':
        loss1 = train_phase(T1, bg1, 'self')
        loss2 = train_phase(T2, bg2, 'cross', phase_freeze_enc=freeze_enc)
    elif arm == 'self_continue':
        loss1 = train_phase(T1, bg1, 'self')
        loss2 = train_phase(T2, bg2, 'self', phase_freeze_enc=freeze_enc)
    elif arm == 'direct_cross':
        loss1 = train_phase(T1, bg2, 'cross')
        loss2 = train_phase(T2, bg2, 'cross', phase_freeze_enc=freeze_enc)
    elif arm == 'mixed_stage2':
        loss1 = train_phase(T1, bg1, 'self')
        loss2 = train_phase(T2, bg2, 'mixed', phase_freeze_enc=freeze_enc)
    else:
        raise ValueError(arm)

    # Build evaluation tensors (fresh AR continuation, independent labels)
    te_S, te_A, te_Y = S[test_idx], A[test_idx], Y[test_idx]
    rng_te = np.random.default_rng(999)
    n_te = len(te_S)
    gA_te0 = rng_te.normal(0, 1, (n_te, d_bg)).astype(np.float32)
    gB_te0 = rng_te.normal(0, 1, (n_te, d_bg)).astype(np.float32)
    gA_te1 = rho * gA_te0 + math.sqrt(1 - rho ** 2) * rng_te.normal(0, 1, (n_te, d_bg)).astype(np.float32)
    gB_te1 = rho * gB_te0 + math.sqrt(1 - rho ** 2) * rng_te.normal(0, 1, (n_te, d_bg)).astype(np.float32)
    # normalize te decoy using same scale (~unit std)
    gA_te0_t = torch.as_tensor(gA_te0, device=device) @ WA
    gA_te1_t = torch.as_tensor(gA_te1, device=device) @ WA
    gB_te0_t = torch.as_tensor(gB_te0, device=device) @ WB
    gB_te1_t = torch.as_tensor(gB_te1, device=device) @ WB
    xA_ev = torch.as_tensor(obs_from_sid(np.ravel_multi_index(te_S.T, (3, 3, 3, 3)), QA), dtype=torch.float32, device=device) + bg2 * gA_te0_t
    xAn_ev = torch.as_tensor(obs_from_sid(np.ravel_multi_index(te_Y.T, (3, 3, 3, 3)), QA), dtype=torch.float32, device=device) + bg2 * gA_te1_t
    xB_ev = torch.as_tensor(obs_from_sid(np.ravel_multi_index(te_S.T, (3, 3, 3, 3)), QB), dtype=torch.float32, device=device) + bg2 * gB_te0_t
    xBn_ev = torch.as_tensor(obs_from_sid(np.ravel_multi_index(te_Y.T, (3, 3, 3, 3)), QB), dtype=torch.float32, device=device) + bg2 * gB_te1_t

    probe_rows = pool_idx[:1200]
    probe_clean_x = {
        'A': torch.as_tensor(obs_from_sid(np.ravel_multi_index(S[probe_rows].T, (3, 3, 3, 3)), QA), dtype=torch.float32, device=device),
        'B': torch.as_tensor(obs_from_sid(np.ravel_multi_index(S[probe_rows].T, (3, 3, 3, 3)), QB), dtype=torch.float32, device=device),
    }
    ood_s, ood_a, ood_am = build_walk_windows(set(int(x) for x in range(81 * 16)) - train_pids, 512, 8, seed + 900, only_unseen=True)
    # OOD rollout starts from clean initial obs? Use bg2-noisy initial obs for realism:
    rng_o = np.random.default_rng(777)
    ogA = torch.as_tensor(rng_o.normal(0, 1, (len(ood_s), d_bg)).astype(np.float32), device=device) @ WA
    ogB = torch.as_tensor(rng_o.normal(0, 1, (len(ood_s), d_bg)).astype(np.float32), device=device) @ WB
    ood_x0 = {
        'A': torch.as_tensor(obs_from_sid(ood_s[:, 0], QA), dtype=torch.float32, device=device) + bg2 * ogA,
        'B': torch.as_tensor(obs_from_sid(ood_s[:, 0], QB), dtype=torch.float32, device=device) + bg2 * ogB,
    }
    data_ctx = dict(
        te_pack=(None, xA_ev, xB_ev, xAn_ev, xBn_ev),
        te_labels=(te_S, te_Y, gA_te0_t.cpu().numpy(), gB_te0_t.cpu().numpy()),
        te_a=torch.as_tensor(te_A.astype(np.float32), device=device),
        probe_clean_x=probe_clean_x, probe_clean_s=S[probe_rows],
        ood_x0=ood_x0, ood_am=torch.as_tensor(ood_am, device=device), ood_s=ood_s,
        cf_s_base=np.random.default_rng(777).integers(0, 3, size=(256, K)),
        qs={'A': QA, 'B': QB},
    )
    ev = evaluate_relay(model, data_ctx, job)
    summary = {}
    for v in ('A', 'B'):
        for k_, val in ev[v].items():
            summary[f'{v}_{k_}'] = val
    # Average over both views for compact reporting
    avg = {}
    for key in ev['A']:
        avg[key] = round(0.5 * (ev['A'][key] + ev['B'][key]), 4)
    return dict(job=job, arm=arm, seed=seed, l=l, enc_kind=enc_kind, T1=T1, T2=T2, bg1=bg1, bg2=bg2, ema=ema, freeze_enc=freeze_enc, self_aux=self_aux,
                avg=avg, viewA=ev['A'], viewB=ev['B'], loss1=round(loss1, 5), loss2=round(loss2, 5), wall_s=round(time.time() - t0, 1))


def _worker(job):
    try:
        torch.cuda.init()
        return run_relay_job(job)
    except Exception:
        import traceback
        return dict(error=traceback.format_exc(), job=job)


def job_key(j):
    return json.dumps(j, sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='smoke')
    ap.add_argument('--out', default='results/first_principles/relay_smoke.json')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    jobs = []
    if args.stage == 'smoke':
        for bg2 in [0.0, 1.0]:
            for arm, fe in [('relay_cross', False), ('self_continue', False), ('relay_cross', True)]:
                jobs.append(dict(arm=arm, freeze_enc=fe, bg1=0.0, bg2=bg2, T1=3000, T2=3000, l=4, seed=0, ema=0.99))
    elif args.stage == 's1_relay':
        # Main 4-seed comparison: relay vs self-continue vs direct-cross vs freeze-enc relay
        for bg2 in [0.5, 1.0, 2.0]:
            for arm, fe, saux in [
                ('relay_cross', False, 0.0),
                ('self_continue', False, 0.0),
                ('direct_cross', False, 0.0),
                ('relay_cross', True, 0.0),
                ('relay_cross', False, 0.2),
            ]:
                for seed in range(4):
                    jobs.append(dict(arm=arm, freeze_enc=fe, self_aux=saux, bg1=0.0, bg2=bg2,
                                     T1=3000, T2=4000, l=4, seed=seed, ema=0.99))

    elif args.stage == 's2_mlp':
        # Nonlinear narrow-bottleneck slot encoder with two-stage cross-view relay (pure MSE only)
        for bg2 in [0.5, 1.0, 2.0]:
            for arm, fe, saux, ema_v in [
                ('relay_cross', False, 0.0, 0.99),
                ('relay_cross', False, 0.2, 0.99),
                ('relay_cross', True, 0.0, 0.99),
                ('self_continue', False, 0.0, 0.99),
            ]:
                for seed in range(4):
                    jobs.append(dict(arm=arm, freeze_enc=fe, self_aux=saux, bg1=0.0, bg2=bg2,
                                     T1=3000, T2=4000, l=4, seed=seed, ema=ema_v, enc_kind='mlp'))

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
                print(f'[{i}/{len(todo)}] {r["arm"]:15s} fe={int(r["freeze_enc"])} aux={r["self_aux"]} bg2={r["bg2"]} s={r["seed"]} '
                      f'z={a["z_ex"]:.3f} crossP={a["cross_p_ex"]:.3f} selfP={a["self_p_ex"]:.3f} '
                      f'xRoll8={a["cross_roll8"]:.3f} sensSel={a["sens_sel_diag"]:.3f} decR2={a["dec_r2"]:.3f} ({r["wall_s"]}s)', flush=True)
            rows.append(r)
            out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
