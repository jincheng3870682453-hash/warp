# -*- coding: utf-8 -*-
"""
Endogenous anti-drift and self-correction mechanisms (swarm agent: anti-drift).
Rules honored:
  - Decoy 100% ON: x = base_x + eps + spikes; inputs never modified.
  - Labels w['M'], w['D'] are ONLY touched inside evaluation functions, never in training/feedback.
  - Main loss is PURE MSE + single EMA teacher (0.99). Any auxiliary loss has an explicitly
    recorded weight (lambda_anc / lambda_mom), and closed-loop gains are recorded in params.
"""
import argparse
import copy
import json
import math
import msvcrt
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from research.dynamics.mode_gate_phase_transition import build_gate_world
from research.bootstrap.arch_endogenous_v1 import ArchJEPA, PreLNResEnc

import os
OUT_DIR = Path(os.environ.get('JEPA_RESULTS_DIR', str(Path(__file__).resolve().parents[2] / 'results' / 'first_principles')))
OUT_PATH = OUT_DIR / 'ad_results.json'
LOCK_PATH = Path(os.environ.get('JEPA_CACHE_DIR', str(Path(__file__).resolve().parents[2] / '.cache'))) / 'tmp' / 'ad_results.lock'
LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_MS = (500, 1000, 2000, 4000, 8000, 16000, 32000, 60000)


def atomic_save_row(row):
    """Cross-process safe incremental append to ad_results.json."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, 'a+b') as lf:
        lf.seek(0, 2)
        if lf.tell() == 0:
            lf.write(b'0')
            lf.flush()
        lf.seek(0)
        msvcrt.locking(lf.fileno(), msvcrt.LK_LOCK, 1)
        try:
            rows = json.loads(OUT_PATH.read_text(encoding='utf-8')) if OUT_PATH.exists() else []
            keys = {(r['mech_name'], json.dumps(r['params'], sort_keys=True), r['beta'],
                     r['world_seed'], r['seed'], r['T']) for r in rows}
            k = (row['mech_name'], json.dumps(row['params'], sort_keys=True), row['beta'],
                 row['world_seed'], row['seed'], row['T'])
            if k in keys:
                for i, r in enumerate(rows):
                    kr = (r['mech_name'], json.dumps(r['params'], sort_keys=True), r['beta'],
                          r['world_seed'], r['seed'], r['T'])
                    if kr == k:
                        rows[i] = row
                        break
            else:
                rows.append(row)
            tmp = OUT_PATH.with_suffix('.tmp')
            tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
            tmp.replace(OUT_PATH)
        finally:
            lf.seek(0)
            msvcrt.locking(lf.fileno(), msvcrt.LK_UNLCK, 1)


def linear_cka(z1, z2):
    z1 = z1 - z1.mean(0, keepdim=True)
    z2 = z2 - z2.mean(0, keepdim=True)
    g12 = (z1.T @ z2).norm() ** 2
    g11 = (z1.T @ z1).norm()
    g22 = (z2.T @ z2).norm()
    return float(g12 / (g11 * g22).clamp_min(1e-12))


class AntiDriftJEPA(ArchJEPA):
    """PreLNResEnc(dz=64), EMA=0.99, pure prediction MSE + optional internal self-correction."""

    def __init__(self, world, name='base', mech='base', params=None, lr=1.5e-3):
        self.mech = mech
        self.p = dict(params or {})
        self.anchor_start = int(self.p.get('anchor_start', 4000))
        self.ctrl_every = int(self.p.get('ctrl_every', 200))
        # placeholder tensors created before super().__init__ / _capture
        dev = torch.device('cuda')
        self.lam_buf = torch.zeros((), device=dev)
        self.mom_buf = torch.zeros((), device=dev)
        self.ema_d_buf = torch.tensor(float(self.p.get('ema', 0.99)), device=dev)
        self.ema_o_buf = torch.tensor(1.0 - float(self.p.get('ema', 0.99)), device=dev)
        self.lr_buf = torch.tensor(lr, device=dev)
        self.R_buf = torch.eye(64, device=dev)
        self.loss_log = torch.zeros((), device=dev)
        self.mu_ref = torch.zeros(64, device=dev)
        self.cov_ref = torch.eye(64, device=dev) * 10.0
        # permanent frozen reference module allocated BEFORE any graph capture;
        # later updated in-place via load_state_dict so graph tensor addresses never change.
        self.enc_ref = PreLNResEnc(x_dim=128, dz=64, hid=256).to(dev)
        for p in self.enc_ref.parameters():
            p.requires_grad_(False)
        self.enc_ref.eval()
        super().__init__(world, name, ema_list=(0.99,), dz=64, enc_type='res_preln',
                         lr=lr, hor=4, ctx=1, lag=4)
        # override param group lr with capturable 0-dim tensor so closed loop can scale lr in-graph
        for g in self.opt.param_groups:
            if abs(float(g['lr']) - lr) < 1e-12:
                g['lr'] = self.lr_buf
        self.probe_idx = torch.linspace(3000, 52000, 512, device=dev).long()
        self._capture()

    def _make_enc(self):
        return PreLNResEnc(x_dim=self.in_dim, dz=self.dz, hid=256).to(self.device)

    def _aux_loss(self, z):
        m = self.mech
        if m in ('base',):
            return z.sum() * 0.0
        # (all non-base kinds below use frozen reference)
        # anchor branch (reference encoder output on x0 computed in body)
        za = self._za
        if m in ('anc_direct', 'fb_lam', 'fb_combo', 'anc_init_direct', 'fb_best'):
            return F.mse_loss(z, za)
        if m == 'anc_procrustes':
            return F.mse_loss(z @ self.R_buf, za)
        if m == 'anc_cos':
            return F.mse_loss(F.normalize(z, dim=-1), F.normalize(za, dim=-1)) * 64.0
        if m in ('mean_only', 'fb_mean'):
            mu_z = z.mean(0)
            v_scale = self.cov_ref.diag().mean().clamp_min(1e-8)
            return (mu_z - self.mu_ref).pow(2).sum() / (v_scale * z.shape[1])
        if m == 'moment':
            mu_z = z.mean(0)
            zc = z - mu_z
            cov_z = zc.T @ zc / z.shape[0]
            mu_r = self.mu_ref
            cov_r = self.cov_ref
            v_scale = cov_r.diag().mean().clamp_min(1e-8)
            c_scale = cov_r.pow(2).sum().clamp_min(1e-8)
            loss_mu = (mu_z - mu_r).pow(2).sum() / (v_scale * z.shape[1])
            loss_cov = (cov_z - cov_r).pow(2).sum() / c_scale
            return loss_mu + loss_cov
        if m == 'moment_fb':
            mu_z = z.mean(0)
            zc = z - mu_z
            cov_z = zc.T @ zc / z.shape[0]
            mu_r, cov_r = self.mu_ref, self.cov_ref
            v_scale = cov_r.diag().mean().clamp_min(1e-8)
            c_scale = cov_r.pow(2).sum().clamp_min(1e-8)
            return ((mu_z - mu_r).pow(2).sum() / (v_scale * z.shape[1])
                    + (cov_z - cov_r).pow(2).sum() / c_scale)
        raise ValueError(m)

    def body(self):
        self.opt.zero_grad(set_to_none=False)
        raw_pos = (self.step_buf * self.bs + self.arange_bs) % 38000
        idx = self.perm_idx[raw_pos]
        x0 = self.get_obs(idx)
        xt = self.get_obs(idx + self.hor)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z = self.enc(x0)
            out = self._np(self.pred(z).float())
            tk = self.tencs[0](xt).float()
            with torch.no_grad():
                za = self.enc_ref(x0).float()
        loss_main = F.mse_loss(out, tk)
        self._za = za
        loss_anc = self._aux_loss(z.float())
        loss = loss_main + self.lam_buf * loss_anc
        loss.backward()
        params = list(self.opt.param_groups[0]['params']) + [self.w_logit]
        torch.nn.utils.clip_grad_norm_(params, 2.0, foreach=True)
        self.opt.step()
        with torch.no_grad():
            for pt, pe in zip(self.tencs[0].parameters(), self.enc.parameters()):
                pt.mul_(self.ema_d_buf).addcmul_(pe, self.ema_o_buf, value=1.0)
        # log main loss magnitude (EMA smoothed) for diagnostics
        self.loss_log.mul_(0.99).add_(loss_main.detach(), alpha=0.01)

    def _capture(self):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(5):
                self.body()
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            self.body()
        torch.cuda.synchronize()

    @torch.no_grad()
    def _feat(self, pos, module=None):
        module = module or self.enc
        was_training = module.training
        module.eval()
        Z = module(self.get_obs(pos)).float()
        if was_training:
            module.train()
        return Z

    def _teacher_params_vec(self):
        return torch.cat([p.detach().float().reshape(-1) for p in self.tencs[0].parameters()])

    @torch.no_grad()
    def _snapshot_ref(self):
        self.Z_ref = self._feat(self.pos_probe).clone()
        self.Z_ref_c = self.Z_ref - self.Z_ref.mean(0, keepdim=True)
        self.mu_ref_feat = self.Z_ref.mean(0)
        self.rms_ref_feat = self.Z_ref_c.pow(2).mean().sqrt().clamp_min(1e-8)
        # class-conditional centers (labels used ONLY here, for evaluation diagnostics)
        M_pr = self.world['M'][self.pos_probe]
        C_ref = []
        in_dists = []
        for k in range(8):
            zk = self.Z_ref[M_pr == k]
            if zk.shape[0] == 0:
                zk = self.Z_ref[k::8]
            c = zk.mean(0)
            C_ref.append(c)
            in_dists.append((zk - c).norm(dim=-1).mean())
        self.C_ref = torch.stack(C_ref, dim=0)  # [8, dz] ordered by true class id
        self.r_in_ref = torch.stack(in_dists).mean().clamp_min(1e-8)
        # inter-center pairwise mean distance at ref
        cd = torch.cdist(self.C_ref, self.C_ref)
        self.between_ref = cd[~torch.eye(8, dtype=torch.bool, device=cd.device)].mean().clamp_min(1e-8)
        self.w_ref_vec = self._teacher_params_vec().clone()

    def _geom_metrics(self, Z):
        Zc = Z - Z.mean(0, keepdim=True)
        cka = linear_cka(Z, self.Z_ref)
        # unaligned raw-coordinate normalized Frobenius distance (includes rotation + anisotropy)
        coord_dist = float(((Z / Z.norm().clamp_min(1e-8)) - (self.Z_ref / self.Z_ref.norm().clamp_min(1e-8))).norm())
        mean_shift = float((Z.mean(0) - self.mu_ref_feat).norm() / self.rms_ref_feat)
        scale_ratio = float(Z.norm() / self.Z_ref.norm().clamp_min(1e-8))
        M_pr = self.world['M'][self.pos_probe]
        C_t = torch.stack([Z[M_pr == k].mean(0) if (M_pr == k).any() else Z.mean(0) for k in range(8)], 0)
        # Hungarian match C_t to C_ref by Euclidean distance so permutation is not counted as drift
        dmat = torch.cdist(C_ref_norm(self.C_ref), C_ref_norm(C_t)).cpu().numpy()
        r_ind, c_ind = linear_sum_assignment(dmat)
        perm = np.zeros(8, dtype=int)
        for r, c in zip(r_ind, c_ind):
            perm[r] = c
        C_match = C_t[torch.from_numpy(perm).to(C_t.device)]
        cos_shift = float((1 - F.cosine_similarity(self.C_ref, C_match, dim=-1)).mean())
        center_shift_rel = float((self.C_ref - C_match).norm(dim=-1).mean() / self.r_in_ref)
        # compactness: mean intra-class radius / mean inter-class center distance (lower = tighter)
        intra = torch.stack([(Z[M_pr == k] - Z[M_pr == k].mean(0)).norm(dim=-1).mean()
                             if (M_pr == k).any() else torch.tensor(0.0, device=Z.device) for k in range(8)]).mean()
        cd_t = torch.cdist(C_t, C_t)
        inter = cd_t[~torch.eye(8, dtype=torch.bool, device=Z.device)].mean().clamp_min(1e-8)
        compactness = float(intra / inter)
        w_drift = float((self._teacher_params_vec() - self.w_ref_vec).norm() / self.w_ref_vec.norm().clamp_min(1e-8))
        return dict(cka=round(cka, 4), coord_dist=round(coord_dist, 4),
                    mean_shift=round(mean_shift, 4), scale_ratio=round(scale_ratio, 4),
                    center_cos_shift=round(cos_shift, 4), center_shift_rel=round(center_shift_rel, 4),
                    compactness=round(compactness, 4), w_drift=round(w_drift, 4))

    @torch.no_grad()
    def _setup_enc_ref(self, kind):
        src = self.tencs[0] if kind == 'ema4000' else self.enc
        self.enc_ref.load_state_dict(src.state_dict())  # in-place copy: CUDA graph stays valid
        self.enc_ref.eval()
        # fixed reference moments computed on a fixed internal probe (no labels)
        zr = self._feat(self.probe_idx, self.enc_ref)
        mu = zr.mean(0)
        zc = zr - mu
        self.mu_ref.copy_(mu)
        self.cov_ref.copy_(zc.T @ zc / zr.shape[0])

    @torch.no_grad()
    def _update_procrustes(self, z, za):
        # orthogonal Procrustes R minimizing || z R - za ||_F via SVD of z^T za
        m = (z.T @ za).float()
        u, _, vh = torch.linalg.svd(m, full_matrices=False)
        self.R_buf.copy_(u @ vh)

    @torch.no_grad()
    def _lloyd_compactness(self, X, k=8, iters=15):
        """Deterministic label-free KMeans (farthest-point init) compactness = intra/inter ratio."""
        c0 = X[X.sub(X.mean(0)).norm(dim=-1).argmax()]
        centers = [c0]
        dmin = (X - c0).pow(2).sum(-1)
        for _ in range(k - 1):
            nxt = dmin.argmax()
            centers.append(X[nxt])
            dmin = torch.minimum(dmin, (X - X[nxt]).pow(2).sum(-1))
        C = torch.stack(centers, 0)
        for _ in range(iters):
            dist = torch.cdist(X, C)
            lab = dist.argmin(-1)
            for j in range(k):
                mask = lab == j
                if mask.any():
                    C[j] = X[mask].mean(0)
        dist = torch.cdist(X, C)
        lab = dist.argmin(-1)
        intra = dist.gather(1, lab[:, None]).mean()
        inter_d = torch.cdist(C, C)
        inter = inter_d[~torch.eye(k, dtype=torch.bool, device=X.device)].mean().clamp_min(1e-8)
        return float(intra / inter)

    def run_ad(self, T, seed, milestones=DEFAULT_MS, progress=False):
        torch.manual_seed(seed * 1000 + 31)
        self.enc.load_state_dict(self._make_enc().state_dict())
        for tenc in self.tencs:
            tenc.load_state_dict(self.enc.state_dict())
        torch.manual_seed(seed * 1000 + 531)
        for m in self.pred.modules():
            if isinstance(m, nn.Linear):
                m.reset_parameters()
        with torch.no_grad():
            self.w_logit.zero_()
        for st in self.opt.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    v.zero_()
        self.step_buf.fill_(0)
        self.loss_log.zero_()

        # mechanism static config
        lam_fixed = float(self.p.get('lambda_anc', 0.0))
        # All snapshot-based fixed anchors are OFF (weight 0) before anchor_start (default step 4000).
        # Closed-loop and initial-encoder anchors start at their own anchor_start with 0 initial lambda.
        self.lam_buf.fill_(0.0)
        self.mom_buf.fill_(0.0)
        base_ema = float(self.p.get('ema', 0.99))
        self.ema_d_buf.fill_(base_ema)
        self.ema_o_buf.fill_(1.0 - base_ema)
        base_lr = float(self.p.get('lr', 1.5e-3))
        self.lr_buf.fill_(base_lr)
        R_buf_is_used = (self.mech == 'anc_procrustes')

        # closed-loop state (PI controller on log lambda + optional lr/ema feedback)
        lam_min = float(self.p.get('lam_min', 0.0))
        lam_max = float(self.p.get('lam_max', 0.2))
        lam0 = float(self.p.get('lam0', 0.01))
        d_target = float(self.p.get('d_target', 0.2))  # target internal drift signal ceiling
        kp = float(self.p.get('kp', 0.5))
        ki = float(self.p.get('ki', 0.5))
        integ = 0.0
        cur_lam = lam_min
        ema_hi = float(self.p.get('ema_hi', 0.995))
        lr_min_scale = float(self.p.get('lr_min_scale', 0.25))
        # fb_best state (label-free best-compactness ratchet + closed-loop corrective anchor)
        q_best = float('inf')
        fb_lam_cur = 0.0
        fb_integ = 0.0
        tol_q = float(self.p.get('tol_q', 0.05))
        d_target_best = float(self.p.get('d_target', 0.4))
        ratchet_gain = float(self.p.get('ratchet_gain', 0.01))

        self.enc.train(); self.pred.train()
        self.pos_probe = torch.linspace(55000, 62000, 2048, device=self.device).long()
        mset = set(milestones)
        ms_dict = {}
        t0 = time.time()
        if self.mech == 'anc_init_direct' and self.anchor_start <= 1:
            self._setup_enc_ref(self.p.get('ref_kind', 'init'))
            self.lam_buf.fill_(lam_fixed)
        for s in range(1, T + 1):
            self.step_buf.fill_(s - 1)
            self.g.replay()

            # load frozen reference encoder once at anchor_start (in-place; CUDA graph stays valid)
            if s == max(1, self.anchor_start) and self.mech not in ('base', 'anc_init_direct', 'fb_best'):
                self._setup_enc_ref(self.p.get('ref_kind', 'snapshot4000'))
            # fb_best: initialize reference encoder at anchor_start, then ratchet reference forward
            # only when internal label-free cluster compactness improves; never ratchet back to worse states.
            if self.mech == 'fb_best':
                if s == max(1, self.anchor_start):
                    self._setup_enc_ref('snapshot4000')  # loads current (s=anchor_start) encoder into enc_ref
                    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        zp = self.enc(self.get_obs(self.probe_idx)).float()
                    self.zref_fb = zp.clone()
                    q_best = self._lloyd_compactness(zp)
                elif s > max(1, self.anchor_start) and (s - self.anchor_start) % self.ctrl_every == 0:
                    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        zp = self.enc(self.get_obs(self.probe_idx)).float()
                    q_now = self._lloyd_compactness(zp)
                    if q_now < q_best * (1.0 - ratchet_gain):
                        # structure became more compact -> move internal ruler up to current encoder
                        self._setup_enc_ref('snapshot4000')
                        self.zref_fb.copy_(zp)
                        q_best = q_now
                        fb_integ *= 0.5
                    zrc = self.zref_fb - self.zref_fb.mean(0, keepdim=True)
                    d_f = float((zp - self.zref_fb).norm() / zrc.norm().clamp_min(1e-8))
                    err = float(self.p.get('wq', 5.0)) * max(0.0, q_now / q_best - 1.0 - tol_q) + max(0.0, d_f - d_target_best)
                    if err > 0:
                        fb_integ = min(lam_max, fb_integ + ki * err * (self.ctrl_every / 1000.0))
                        fb_lam_cur = min(lam_max, kp * err + fb_integ)
                    else:
                        fb_integ *= 0.9
                        fb_lam_cur = max(lam_min, fb_lam_cur * 0.85)
                    self.lam_buf.fill_(fb_lam_cur)
            # fixed-weight auxiliary anchors switch on at anchor_start; closed-loop sets lam dynamically
            if s == max(1, self.anchor_start) and self.mech in ('anc_direct', 'anc_procrustes', 'anc_cos', 'moment', 'mean_only'):
                self.lam_buf.fill_(lam_fixed)
            # update online Procrustes R outside graph (every 10 steps once active)
            if R_buf_is_used and s >= self.anchor_start:
                proc_every = int(self.p.get('proc_every', 50))
                if (s - self.anchor_start) % proc_every == 0 or s == self.anchor_start:
                    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        z_p = self.enc(self.get_obs(self.probe_idx)).float()
                        za_p = self.enc_ref(self.get_obs(self.probe_idx)).float()
                    self._update_procrustes(z_p, za_p)

            # closed-loop feedback controller (internal label-free signals only)
            if self.mech in ('fb_lam', 'fb_combo', 'moment_fb', 'fb_mean') and s >= self.anchor_start and (s - self.anchor_start) % self.ctrl_every == 0:
                with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    zp = self.enc(self.get_obs(self.probe_idx)).float()
                    zr_ref = self.enc_ref(self.get_obs(self.probe_idx)).float()
                # label-free internal drift signals on fixed probe (no labels):
                # rel_dev = unaligned displacement ||Zt - Zref|| / ||Zref - mean(Zref)|| (translation+scale+rotation)
                zrc = zr_ref - zr_ref.mean(0, keepdim=True)
                d_rel = float((zp - zr_ref).norm() / zrc.norm().clamp_min(1e-8))
                # normalized mean shift relative to reference RMS
                d_mean = float((zp.mean(0) - zr_ref.mean(0)).norm() / (zrc.pow(2).mean().sqrt().clamp_min(1e-8)))
                d_coord = float(((zp / zp.norm().clamp_min(1e-8)) - (zr_ref / zr_ref.norm().clamp_min(1e-8))).norm())
                d_cka = math.sqrt(max(0.0, 1.0 - linear_cka(zp, zr_ref))) * 2.0
                sig_kind = self.p.get('signal', 'mean_shift' if self.mech == 'fb_mean' else 'rel_dev')
                d = {'rel_dev': d_rel, 'mean_shift': d_mean, 'coord': d_coord, 'cka': d_cka}[sig_kind]
                err = d - d_target
                dt_c = self.ctrl_every / 1000.0
                # linear-domain PI on auxiliary anchor weight with leaky integral below target
                if err < 0:
                    integ *= 0.85
                else:
                    integ = min(2.0, integ + err * dt_c * ki)
                cur_lam = lam0 * 0.0 + kp * max(0.0, err) + integ if err >= 0 else max(lam_min, cur_lam * 0.85)
                cur_lam = max(lam_min, min(lam_max, cur_lam))
                self.lam_buf.fill_(cur_lam)
                if self.mech == 'fb_combo':
                    # when internal drift exceeds high threshold, slow teacher & lower lr temporarily
                    ratio = max(0.0, d / max(d_target, 1e-8) - 1.0)
                    lr_scale = max(lr_min_scale, 1.0 / (1.0 + float(self.p.get('lr_k', 4.0)) * ratio))
                    ema_now = base_ema + (ema_hi - base_ema) * min(1.0, ratio)
                    self.lr_buf.fill_(base_lr * lr_scale)
                    self.ema_d_buf.fill_(ema_now)
                    self.ema_o_buf.fill_(1.0 - ema_now)

            if s in mset:
                e = self._eval(n=2048, do_km=True)  # pos=linspace(55000,62000,2048), reg=5.0, KMeans n_init=4 rs=0
                rec = dict(lin_M=e['lin_M'], km_ari=e['km_ari'], R2_D=e['R2_D'],
                           loss_main=round(float(self.loss_log), 5),
                           lam_eff=round(float(self.lam_buf), 6),
                           ema_eff=round(float(self.ema_d_buf), 5),
                           lr_eff=float(self.lr_buf))
                if self.mech == 'fb_best':
                    rec['q_best'] = round(q_best, 4) if q_best != float('inf') else None
                if s == 4000:
                    self._snapshot_ref()
                    rec.update(cka=1.0, coord_dist=0.0, mean_shift=0.0, scale_ratio=1.0,
                               center_cos_shift=0.0, center_shift_rel=0.0,
                               compactness=rec_compact(self),
                               w_drift=0.0)
                elif s > 4000 and hasattr(self, 'Z_ref'):
                    rec.update(self._geom_metrics(self._feat(self.pos_probe)))
                Z_now = self._feat(self.pos_probe)
                if s == 8000:
                    self.Z_ref8 = Z_now.clone()
                    self.Z_ref8_c = Z_now - Z_now.mean(0, keepdim=True)
                    self.mu_ref8 = Z_now.mean(0)
                    self.rms_ref8 = self.Z_ref8_c.pow(2).mean().sqrt().clamp_min(1e-8)
                    self.w_ref8 = self._teacher_params_vec().clone()
                if hasattr(self, 'Z_ref8'):
                    rec['cka8k'] = round(1.0 if s == 8000 else linear_cka(Z_now, self.Z_ref8), 4)
                    rec['mean_shift8k'] = round(float((Z_now.mean(0) - self.mu_ref8).norm() / self.rms_ref8), 4)
                    rec['w_drift8k'] = round(float((self._teacher_params_vec() - self.w_ref8).norm() / self.w_ref8.norm().clamp_min(1e-8)), 4)
                ms_dict[s] = rec
                if progress:
                    gtxt = f" cka={rec.get('cka')} cd={rec.get('coord_dist')} wdr={rec.get('w_drift')}" if s >= 4000 else ''
                    print(f"    s={s:5d} linM={rec['lin_M']:.4f} ARI={rec['km_ari']:.3f} R2D={rec['R2_D']:.3f}"
                          f"{gtxt} lam={rec['lam_eff']:.4f} ema={rec['ema_eff']:.4f}", flush=True)
        # capture final compactness_at_4000 cleanly (recompute at 4000 stored in _compact_4000)
        for k in list(ms_dict.keys()):
            if k <= 4000 and 'compactness' not in ms_dict[k]:
                ms_dict[k]['compactness'] = None
        torch.cuda.synchronize()
        out = dict(mech_name=self.mech, params=dict(self.p), beta=self.p['beta'], world_seed=self.p['world_seed'],
                   seed=seed, T=T, milestones_dict={str(k): v for k, v in sorted(ms_dict.items())},
                   sec=round(time.time() - t0, 2))
        fin = ms_dict[max(ms_dict)]
        out.update(lin_M=fin['lin_M'], km_ari=fin['km_ari'], R2_D=fin['R2_D'])
        return out


def C_ref_norm(c):
    return c / c.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def rec_compact(self):
    Z = self.Z_ref
    M_pr = self.world['M'][self.pos_probe]
    intra = torch.stack([(Z[M_pr == k] - Z[M_pr == k].mean(0)).norm(dim=-1).mean()
                         if (M_pr == k).any() else torch.tensor(0.0, device=Z.device) for k in range(8)]).mean()
    cd_t = torch.cdist(self.C_ref, self.C_ref)
    inter = cd_t[~torch.eye(8, dtype=torch.bool, device=Z.device)].mean().clamp_min(1e-8)
    return round(float(intra / inter), 4)


MECH_PRESETS = {
    'base': ('base', {}),
    'anc_direct': ('anc_direct', {}),
    'anc_procrustes': ('anc_procrustes', {}),
    'anc_cos': ('anc_cos', {}),
    'moment': ('moment', {}),
    'mean_only': ('mean_only', {}),
    'fb_lam': ('fb_lam', {}),
    'fb_combo': ('fb_combo', {}),
    'fb_mean': ('fb_mean', {'signal': 'mean_shift', 'd_target': 2.0, 'kp': 0.02, 'ki': 0.05, 'lam_min': 0.0, 'lam_max': 0.1}),
    'fb_best': ('fb_best', {'kp': 0.05, 'ki': 0.05, 'lam_min': 0.0, 'lam_max': 0.1,
                            'ctrl_every': 500, 'tol_q': 0.05, 'd_target': 0.4, 'wq': 5.0}),
    # class 1: Procrustes / frozen-reference auxiliary anchor
    'anc_direct_001': ('anc_direct', {'lambda_anc': 0.01}),
    'anc_direct_003': ('anc_direct', {'lambda_anc': 0.03}),
    'anc_direct_01': ('anc_direct', {'lambda_anc': 0.1}),
    'anc_proc_003': ('anc_procrustes', {'lambda_anc': 0.03}),
    'anc_proc_01': ('anc_procrustes', {'lambda_anc': 0.1}),
    'anc_cos_001': ('anc_cos', {'lambda_anc': 0.01}),
    'anc_init_0001': ('anc_init_direct', {'lambda_anc': 0.001, 'anchor_start': 0}),
    'anc_ema_003': ('anc_direct', {'lambda_anc': 0.03, 'ref_kind': 'ema4000'}),
    # class 2: mean/scale/covariance invariant self-calibration
    'moment_003': ('moment', {'lambda_anc': 0.03}),
    'moment_01': ('moment', {'lambda_anc': 0.1}),
    'mean_only_003': ('mean_only', {'lambda_anc': 0.03}),
    'mean_only_01': ('mean_only', {'lambda_anc': 0.1}),
    # class 3: closed-loop feedback controllers
    'fb_lam_coord02': ('fb_lam', {'lam0': 0.01, 'lam_min': 0.0, 'lam_max': 0.15,
                                  'd_target': 0.15, 'kp': 2.0, 'ki': 1.0, 'signal': 'coord'}),
    'fb_combo_coord02': ('fb_combo', {'lam0': 0.01, 'lam_min': 0.0, 'lam_max': 0.15,
                                      'd_target': 0.15, 'kp': 2.0, 'ki': 1.0, 'signal': 'coord',
                                      'ema_hi': 0.995, 'lr_min_scale': 0.3, 'lr_k': 4.0}),
    'fb_cka': ('fb_lam', {'lam0': 0.01, 'lam_min': 0.0, 'lam_max': 0.15,
                          'd_target': 0.1, 'kp': 2.0, 'ki': 1.0, 'signal': 'cka'}),
}


def build_jobs(spec):
    jobs = []
    for item in spec:
        mech_key, beta, T, seeds = item
        mech, p = MECH_PRESETS[mech_key]
        p = dict(p)
        p['beta'] = beta
        p['world_seed'] = 4242
        for sd in seeds:
            jobs.append((mech_key, mech, p, beta, T, sd))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', default='baseline')
    ap.add_argument('--jobs', default='', help='semicolon list of mech_key:beta:T:s1,s2,s3')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(4)

    jobs = []
    if args.jobs:
        for part in args.jobs.split(';'):
            head, b, T, sds = part.split(':')
            if '[' in head:
                mk, ov = head[:-1].split('[', 1)
            else:
                mk, ov = head, ''
            mech, p = MECH_PRESETS[mk]
            p = dict(p)
            if ov:
                for kv in ov.split(','):
                    k, v = kv.split('=')
                    p[k] = int(v) if v.lstrip('-').isdigit() else float(v) if v.replace('.', '', 1).lstrip('-').isdigit() else v
            p['beta'] = float(b); p['world_seed'] = 4242
            label = mk if not ov else f"{mk}[{ov}]"
            for sd in [int(x) for x in sds.split(',')]:
                jobs.append((label, mech, dict(p), float(b), int(T), int(sd)))
    elif args.phase == 'baseline':
        jobs = build_jobs([
            ('base', 0.05, 60000, [0, 1, 2]),
            ('base', 0.03, 60000, [0, 1, 2]),
        ])

    worlds = {}
    models = {}
    for mk, mech, p, b, T, sd in jobs:
        if b not in worlds:
            worlds[b] = build_gate_world('cuda', beta=b, seed=4242)
        key = (mk, b)
        # also include params in cache key in case of overrides
        key = (mk, b, json.dumps(p, sort_keys=True))
        if key not in models:
            models[key] = AntiDriftJEPA(worlds[b], name=mk, mech=mech, params=p)
        m = models[key]
        # check done under lock-free read (atomic write guarantees complete file)
        rows = json.loads(OUT_PATH.read_text(encoding='utf-8')) if OUT_PATH.exists() else []
        done = {(r['mech_name'], json.dumps(r['params'], sort_keys=True), r['beta'],
                 r['world_seed'], r['seed'], r['T']) for r in rows}
        dk = (mech, json.dumps(p, sort_keys=True), b, 4242, sd, T)
        if dk in done and not args.force:
            print(f"SKIP {mk} b={b} T={T} s={sd} (done)", flush=True)
            continue
        ms = tuple(x for x in DEFAULT_MS if x <= T)
        if T not in ms:
            ms = tuple(sorted(ms + (T,)))
        print(f"RUN {mk} ({mech}) b={b} T={T} seed={sd} params={p}", flush=True)
        r = m.run_ad(T, sd, milestones=ms, progress=True)
        # mech_name should identify preset for readability, keep mechanism kind in params
        r['mech_name'] = mk
        r['mech_kind'] = mech
        atomic_save_row(r)
        print(f"DONE {mk} b={b} T={T} seed={sd} in {r['sec']}s: final linM={r['lin_M']:.4f} ARI={r['km_ari']:.3f} R2D={r['R2_D']}", flush=True)
        del m
        models.pop(key, None)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
