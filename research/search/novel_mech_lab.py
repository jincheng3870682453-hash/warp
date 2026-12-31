# -*- coding: utf-8 -*-
"""Lab for testing candidate internal mechanisms for pure-MSE JEPA self-organization.

Strict rules for every run:
- Loss is unweighted pure MSE to an EMA target encoder (no contrastive, no variance/cov terms,
  no Procrustes or anchor loss terms). Weight decay defaults to 0.0.
- Labels M and D are NEVER read during training; used only in eval_metrics.
- Decoy (background interference) is ON at 100% power from step 0; observations untouched.
- Online encoder backbone is a plain 3-layer MLP without residual skip (unless a mechanism
  explicitly defines its own internal recurrent/routing computation).
"""
import copy
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from research.dynamics.mode_gate_phase_transition import build_gate_world

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = Path(os.environ.get('NM_OUT', str(ROOT / 'results' / 'first_principles' / 'novel_mech_results.json')))


def mlp(d_in, hid=256, d_out=64):
    return nn.Sequential(nn.Linear(d_in, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, d_out))


class MechEncoder(nn.Module):
    """Plain MLP encoder with one optional internal mechanism operator inside forward."""

    def __init__(self, lags, dz=64, hid=256, mech='baseline', mkw=None):
        super().__init__()
        self.lags = tuple(lags)
        self.mech = mech
        self.mkw = dict(mkw or {})
        self.in_dim = 128 * len(self.lags)
        self.dz = dz
        self.core = mlp(self.in_dim, hid, dz)
        self.mname = mech

        # A1: precision gain feedback buffers (per output dim)
        if mech == 'precision_gate':
            self.register_buffer('err_var', torch.ones(dz))

        # A2: consensus gate auxiliary context heads (need short vs long lag slices)
        if mech == 'consensus_gate':
            self.short_lags = tuple(l for l in self.lags if l <= 2)
            self.long_lags = tuple(self.lags)
            # map global lag indices inside self.lags
            self.s_idx = [self.lags.index(l) for l in self.short_lags]
            self.l_idx = [self.lags.index(l) for l in self.long_lags]
            self.short_head = mlp(128 * len(self.s_idx), 128, dz)
            self.long_head = mlp(128 * len(self.l_idx), 128, dz)

        # A3: budget softmax channel gains (parameter trained via pure MSE backprop)
        if mech == 'budget_gain':
            self.s_gain = nn.Parameter(torch.zeros(dz))

    def split_lags(self, xb):
        # xb is concatenation of lags in order self.lags
        return [xb[:, 128 * i:128 * (i + 1)] for i in range(len(self.lags))]

    def apply_gain_op(self, z, xb=None, future_err_sq=None):
        m = self.mech
        if m == 'precision_gate':
            alpha = self.mkw.get('alpha', 0.5)
            gmin, gmax = self.mkw.get('gmin', 0.3), self.mkw.get('gmax', 3.0)
            ev = self.err_var
            g = (ev / ev.mean().clamp_min(1e-8)).pow(-alpha).clamp(gmin, gmax)
            return z * g

        if m == 'consensus_gate':
            parts = self.split_lags(xb)
            xs = torch.cat([parts[i] for i in self.s_idx], dim=-1)
            xl = torch.cat([parts[i] for i in self.l_idx], dim=-1)
            us = self.short_head(xs)
            ul = self.long_head(xl)
            d = (us - ul).abs() / (us.abs() + ul.abs() + 1e-3)  # 0..2 range
            power = self.mkw.get('power', 1.0)
            gmin = self.mkw.get('gmin', 0.15)
            g = ((1.0 - d * 0.5).clamp(0.0, 1.0)).pow(power) + gmin
            g = g / g.mean(dim=-1, keepdim=True).clamp_min(1e-4)
            return z * g

        if m == 'budget_gain':
            tau = self.mkw.get('tau', 1.0)
            gsize = self.mkw.get('group', self.dz)
            if gsize >= self.dz:
                w = F.softmax(self.s_gain / tau, dim=0) * self.dz
            else:
                g_reshape = self.s_gain.view(-1, gsize)
                w = (F.softmax(g_reshape / tau, dim=1) * gsize).view(-1)
            return z * w

        return z

    def forward(self, xb):
        z = self.core(xb)
        if self.mname in ('qr_norm', 'qr_budget'):
            # batch Gram orthonormalization operator on output: Z = Q R -> sqrt(dz) * Q
            Q, R = torch.linalg.qr(z.float(), mode='reduced')
            # sign determinism so Q doesn't flip sign arbitrarily step-to-step
            sgn = torch.sign(torch.diagonal(R, dim1=0, dim2=1)).clamp_min(0.0) * 2.0 - 1.0
            # avoid sign(0)= -1 via torch.where
            sgn = torch.where(torch.diagonal(R, dim1=0, dim2=1) >= 0, torch.ones_like(sgn), -torch.ones_like(sgn))
            z = (Q * sgn.unsqueeze(0) * (self.dz ** 0.5)).to(z.dtype)
        if self.mech == 'precision_gate':
            z = self.apply_gain_op(z, xb)
        elif self.mech in ('consensus_gate', 'budget_gain'):
            z = self.apply_gain_op(z, xb)
        ktop = int(self.mkw.get('ktop', 0))
        if ktop > 0:
            k = min(ktop, self.dz)
            idx_t = torch.topk(z.abs(), k, dim=-1).indices
            mask = torch.zeros_like(z).scatter_(-1, idx_t, 1.0)
            if self.mkw.get('ste', True):
                z = z + (z * mask - z).detach()
            else:
                z = z * mask
        sth = float(self.mkw.get('sthresh', 0.0))
        if sth > 0:
            z = torch.sign(z) * F.relu(z.abs() - sth)
        return z


class MechModel(nn.Module):
    """Full trainable structure for both frame-wise and segment mechanisms."""

    def __init__(self, mech, lags, dz=64, hid=256, mkw=None):
        super().__init__()
        self.mech = mech
        self.mkw = dict(mkw or {})
        self.lags = tuple(lags)
        self.dz = dz
        self.enc = MechEncoder(self.lags, dz, hid, mech, self.mkw)
        if mech == 'hysteretic_routing':
            K = self.mkw.get('K', 8)
            self.router = nn.Linear(dz, K)
            self.experts = nn.ModuleList([
                nn.Sequential(nn.Linear(dz, 128), nn.SiLU(), nn.Linear(128, dz)) for _ in range(K)
            ])
        elif mech in ('error_state', 'leaky_state'):
            # state update uses current obs latent and predicted obs latent
            self.u_net = nn.Linear(2 * dz, dz)
            self.p_state = nn.Linear(dz, dz)
            self.out_head = nn.Sequential(nn.Linear(dz, 128), nn.SiLU(), nn.Linear(128, dz))
        elif mech == 'group_pred':
            G = int(self.mkw.get('G', 8))
            gs = dz // G
            self.gs = gs
            self.G = G
            self.gpreds = nn.ModuleList([
                nn.Sequential(nn.Linear(gs, int(self.mkw.get('h_hid', 256))), nn.SiLU(), nn.Linear(int(self.mkw.get('h_hid', 256)), gs)) for _ in range(G)
            ])
        else:
            self.pred = mlp(dz, 256, dz)


class NovelMechJEPA:
    def __init__(self, world, mech, lags=(1,), dz=64, hid=256, ema=0.99, lr=1.5e-3, wd=0.0, hor=4, bs=128, mkw=None):
        self.world = world
        self.mech = mech
        self.mkw = dict(mkw or {})
        self.kw = dict(lags=list(lags), dz=dz, hid=hid, ema=ema, lr=lr, wd=wd, hor=hor, bs=bs, mkw=dict(mkw or {}))
        self.dz, self.ema, self.hor, self.bs = dz, ema, hor, bs
        self.device = torch.device('cuda')
        self.x_all = (world['base_x'] + world['eps'] + world['spikes']).float().contiguous()
        self.net = MechModel(mech, lags, dz, hid, self.mkw).to(self.device)
        self.tenc = copy.deepcopy(self.net.enc).to(self.device)
        self.fenc = copy.deepcopy(self.net.enc).to(self.device)
        for fp_ in self.fenc.parameters():
            fp_.requires_grad_(False)
        self.fenc.eval()
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        self.tenc.eval()
        self.pred = self.net.pred if hasattr(self.net, 'pred') else None
        params = list(self.net.parameters())
        self.lags = tuple(lags)
        self.lags_list = [int(l) for l in self.lags]
        self.is_proto = (mech == 'prototype_dict')
        self.is_mem = (mech == 'mem_retrieval')
        self.Kp = int(self.mkw.get('Kp', 16))
        self.Nmem = int(self.mkw.get('Nmem', 8192))
        if self.is_proto:
            self.proto_z = torch.zeros(self.Kp, dz, device=self.device)
            self.proto_v = torch.zeros(self.Kp, dz, device=self.device)
        if self.is_mem:
            self.mem_z = torch.zeros(self.Nmem, dz, device=self.device)
            self.mem_y = torch.zeros(self.Nmem, dz, device=self.device)
            self.mem_ptr = torch.zeros((), dtype=torch.long, device=self.device)
        self.lags_t = torch.tensor(list(lags), device=self.device, dtype=torch.long)
        self.opt_kind = self.mkw.get('opt_kind', 'adamw')
        if self.opt_kind == 'muon':
            muon_params, adam_params = [], []
            for name, p_ in self.net.named_parameters():
                if p_.ndim == 2 and name.startswith('enc.') and not any(s in name for s in ('router',)):
                    muon_params.append(p_)
                else:
                    adam_params.append(p_)
            self.muon_params = muon_params
            self.opt_muon = torch.optim.Muon if hasattr(torch.optim, 'Muon') else None
            # custom momentum buffers preallocated for graph capture
            self.muon_buf = torch.zeros_like(torch.stack([torch.zeros(1)], dim=0))  # replaced below with per-param list tensors
            self.muon_bufs = [torch.zeros_like(p_) for p_ in muon_params]
            self.muon_mom = float(self.mkw.get('muon_mom', 0.95))
            self.muon_lr = float(self.mkw.get('muon_lr', lr))
            self.muon_wd = float(wd)
            self.opt = torch.optim.AdamW(adam_params, lr=lr, weight_decay=wd, capturable=True, foreach=True)
        else:
            self.muon_params = []
            self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd, capturable=True, foreach=True)
        rho_t = float(self.mkw.get('rho_t', 0.7))
        wtw = torch.ones(int(self.mkw.get('tw', 1)), dtype=torch.float32) if self.mkw.get('boxcar', False) else torch.tensor([rho_t ** j for j in range(int(self.mkw.get('tw', 1)))], dtype=torch.float32)
        self.tw_wts = (wtw / wtw.sum()).to(self.device)
        self.step_buf = torch.zeros((), dtype=torch.long, device=self.device)
        self.perm_buf = torch.arange(38000, device=self.device, dtype=torch.long)
        self.use_perm = bool(self.mkw.get('perm_epoch', False))
        self.bs_t = torch.arange(bs, device=self.device, dtype=torch.long)
        self.loss_buf = torch.zeros((), device=self.device)
        self.g = None
        self._capture()

    def _reset(self, seed):
        torch.manual_seed(seed * 1000 + 101)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                m.reset_parameters()
        if hasattr(self.net.enc, 'err_var'):
            self.net.enc.err_var.fill_(1.0)
        with torch.no_grad():
            if hasattr(self.net.enc, 's_gain'):
                self.net.enc.s_gain.zero_()
        self.tenc.load_state_dict(self.net.enc.state_dict())
        self.fenc.load_state_dict(self.net.enc.state_dict())
        with torch.no_grad():
            if self.is_proto:
                idx_i = torch.linspace(60, 42900, 4096, device=self.device).long()
                z_i = self.net.enc(self._gather_lags(idx_i)).float()
                # farthest-point init
                sel = torch.zeros(self.Kp, dtype=torch.long, device=self.device)
                sel[0] = 0
                dmin = (z_i - z_i[0]).pow(2).sum(-1)
                for k in range(1, self.Kp):
                    sel[k] = dmin.argmax()
                    dmin = torch.minimum(dmin, (z_i - z_i[sel[k]]).pow(2).sum(-1))
                self.proto_z.copy_(z_i[sel])
                fut_i = self._gather_lags(idx_i[sel], extra_off=self.hor)
                self.proto_v.copy_(self.tenc(fut_i).float())
            if self.is_mem:
                idx_m = torch.randint(60, 42900 - self.hor, (self.Nmem,), device=self.device)
                zm = self.net.enc(self._gather_lags(idx_m)).float()
                ym = self.tenc(self._gather_lags(idx_m, extra_off=self.hor)).float()
                self.mem_z.copy_(zm)
                self.mem_y.copy_(ym)
                self.mem_ptr.zero_()
        self.loss_buf.zero_()
        self.step_buf.zero_()
        if self.use_perm:
            self.perm_buf.copy_(torch.randperm(38000, device=self.device) + 2000)
        for mb in getattr(self, 'muon_bufs', []):
            mb.zero_()
        for st in self.opt.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    v.zero_()

    def sample_idx(self, min_off):
        if self.use_perm:
            raw = (self.step_buf * self.bs + self.bs_t) % 38000
            self.step_buf.add_(1)
            return self.perm_buf[raw] + max(0, min_off - 2000)
        return torch.randint(min_off, 43000, (self.bs,), device=self.device)

    def _gather_lags(self, t_idx, extra_off=0):
        # t_idx: [bs] or [bs, L] tensor of base time indices
        return torch.cat([self.x_all[t_idx - int(l) + extra_off] for l in self.lags_list], dim=-1)

    def body(self):
        self.opt.zero_grad(set_to_none=True)
        mkw = self.mkw
        m = self.mech
        lr_scale = mkw.get('lr_scale', 1.0)
        if lr_scale != 1.0:
            for g in self.opt.param_groups:
                g['lr'] = self.kw['lr'] * lr_scale

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            if m in ('error_state', 'leaky_state'):
                L = int(mkw.get('seg_len', 16))
                starts = torch.randint(60, 42900 - L - self.hor, (self.bs,), device=self.device)
                t_idx = starts[:, None] + torch.arange(L, device=self.device)[None, :]  # [bs, L]
                if len(self.lags) == 1:
                    flat_t = (t_idx).reshape(-1)
                    x_flat = self.x_all[flat_t]
                else:
                    flat_t = (t_idx).reshape(-1)
                    x_flat = self._gather_lags(flat_t)
                z_seq = self.net.enc(x_flat).view(self.bs, L, self.dz)
                tz_seq = self.tenc(x_flat).view(self.bs, L, self.dz)  # used only for p_state target-free? no, use z_obs
                del tz_seq
                # Predict future target from state after accumulating steps
                fut_t = t_idx + self.hor
                x_fut = self._gather_lags(fut_t.reshape(-1)).view(self.bs, L, -1)
                tz_fut = self.tenc(x_fut.reshape(-1, x_fut.shape[-1])).view(self.bs, L, self.dz)

                s = torch.zeros(self.bs, self.dz, device=self.device)
                decay = float(mkw.get('decay', 0.9))
                loss = torch.zeros((), device=self.device)
                warm = L // 2
                for k in range(L):
                    z_obs = z_seq[:, k]
                    if m == 'leaky_state':
                        s = decay * s + (1.0 - decay) * z_obs
                    else:
                        p_s = self.net.p_state(s)
                        u = torch.tanh(self.net.u_net(torch.cat([z_obs, p_s], dim=-1)))
                        s = decay * s + (1.0 - decay) * u
                    if k >= warm:
                        pk = self.net.out_head(s)
                        loss = loss + F.mse_loss(pk.float(), tz_fut[:, k].float())
                loss = loss / (L - warm)
            elif m == 'hysteretic_routing':
                L = int(mkw.get('seg_len', 24))
                starts = torch.randint(60, 42900 - L - self.hor, (self.bs,), device=self.device)
                t_idx = starts[:, None] + torch.arange(L, device=self.device)[None, :]
                x_flat = self._gather_lags(t_idx.reshape(-1))
                z_seq = self.net.enc(x_flat).view(self.bs, L, self.dz)
                fut_flat = self._gather_lags((t_idx + self.hor).reshape(-1))
                tz_seq = self.tenc(fut_flat).view(self.bs, L, self.dz)

                logits = self.net.router(z_seq)  # [bs, L, K]
                K = logits.shape[-1]
                ep = torch.stack([e(z_seq) for e in self.net.experts], dim=2)  # [bs, L, K, dz]
                temp = float(mkw.get('temp', 1.0))
                decay = float(mkw.get('decay', 0.9))
                hard = bool(mkw.get('hard', False))
                q = torch.full((self.bs, K), 1.0 / K, device=self.device)
                loss = torch.zeros((), device=self.device)
                warm = int(mkw.get('warm', 4))
                for k in range(L):
                    r_k = F.softmax(logits[:, k] / temp, dim=-1)
                    if decay > 0 and k >= warm:
                        q = decay * q + (1.0 - decay) * r_k
                    else:
                        q = r_k if (decay == 0 or k < warm) else q
                    if hard:
                        idx_top = q.argmax(dim=-1)
                        w_one = F.one_hot(idx_top, K).float()
                        w = q + (w_one - q).detach()  # straight-through
                    else:
                        w = q
                    pk = (w.unsqueeze(-1) * ep[:, k]).sum(dim=1)
                    loss = loss + F.mse_loss(pk.float(), tz_seq[:, k].float())
                loss = loss / L
            elif m in ('prototype_dict', 'mem_retrieval'):
                min_off = max(max(self.lags), self.hor) + 50
                idx = self.sample_idx(min_off)
                x0 = self._gather_lags(idx)
                z = self.net.enc(x0)
                tz = self.tenc(self._gather_lags(idx, extra_off=self.hor))
                pk = self.net.pred(z)
                if m == 'prototype_dict':
                    zd = z.detach().float()
                    tzd = tz.detach().float()
                    pz = self.proto_z.detach()
                    pv_old = self.proto_v.detach()
                    d = torch.cdist(zd, pz)  # [bs, Kp]
                    assign = d.argmin(dim=1)
                    oh_a = F.one_hot(assign, self.Kp).float()
                    cnt = oh_a.sum(0)
                    sum_z = oh_a.T @ zd
                    sum_v = oh_a.T @ tzd
                    mean_z = sum_z / cnt.clamp_min(1.0).unsqueeze(-1)
                    mean_v = sum_v / cnt.clamp_min(1.0).unsqueeze(-1)
                    alpha_loo = float(mkw.get('alpha_loo', 1.0))
                    c_self = cnt[assign]
                    loo = (sum_v[assign] - tzd) / (c_self - 1.0).clamp_min(1.0).unsqueeze(-1)
                    loo = torch.where((c_self >= 4.0).unsqueeze(-1), loo, tzd)
                    base_v = pv_old[assign]
                    tgt = (1.0 - alpha_loo) * base_v + alpha_loo * loo
                    loss = F.mse_loss(pk.float(), tgt.detach())
                    rp = float(mkw.get('rho_p', 0.99))
                    keep = (cnt > 0.0).unsqueeze(-1)
                    new_pz = torch.where(keep, pz * rp + mean_z * (1.0 - rp), pz)
                    new_pv = torch.where(keep, pv_old * rp + mean_v * (1.0 - rp), pv_old)
                    self.proto_z.copy_(new_pz)
                    self.proto_v.copy_(new_pv)
                    self._last_assign = assign
                else:
                    temp = float(mkw.get('temp', 0.1))
                    beta_r = float(mkw.get('beta_r', 0.7))
                    zn = F.normalize(z.detach().float(), dim=-1)
                    mzn = F.normalize(self.mem_z, dim=-1)
                    sim = (zn @ mzn.T) / temp
                    attn = F.softmax(sim, dim=-1)
                    z_ret = (attn @ self.mem_y).detach()
                    tzd = tz.detach().float()
                    tgt = (1.0 - beta_r) * tzd + beta_r * z_ret
                    loss = F.mse_loss(pk.float(), tgt.detach())
                    pos_r = (self.mem_ptr + torch.arange(self.bs, device=self.device, dtype=torch.long)) % self.Nmem
                    self.mem_z[pos_r] = z.detach().float()
                    self.mem_y[pos_r] = tzd
                    self.mem_ptr.add_(self.bs)
            elif m == 'group_pred':
                min_off = max(max(self.lags), self.hor) + 50
                idx = self.sample_idx(min_off)
                x0 = self._gather_lags(idx)
                z = self.net.enc(x0)
                tz = self.tenc(self._gather_lags(idx, extra_off=self.hor))
                zg = z.view(self.bs, self.net.G, self.net.gs)
                tg = tz.view(self.bs, self.net.G, self.net.gs)
                loss = torch.zeros((), device=self.device)
                for gi in range(self.net.G):
                    pg = self.net.gpreds[gi](zg[:, gi])
                    loss = loss + F.mse_loss(pg.float(), tg[:, gi].float())
                loss = loss / self.net.G
            else:
                min_off = max(max(self.lags), self.hor + int(mkw.get('tw', 1)) + 2)
                idx = self.sample_idx(min_off + 50)
                x0 = self._gather_lags(idx)
                z = self.net.enc(x0)
                # optional extra input noise on online view? no, untouched by default
                Wt = int(mkw.get('tw', 1))  # target temporal window length (A5)
                if m == 'anchor_mix':
                    a_fix = float(mkw.get('alpha_fix', 0.2))
                    if Wt <= 1:
                        xt = self._gather_lags(idx, extra_off=self.hor)
                        tz_e = self.tenc(xt)
                        tz_f = self.fenc(xt)
                    else:
                        tz_e = torch.zeros(self.bs, self.dz, device=self.device)
                        tz_f = torch.zeros(self.bs, self.dz, device=self.device)
                        wts = self.tw_wts
                        for j in range(Wt):
                            xj = self._gather_lags(idx, extra_off=self.hor - j)
                            tz_e = tz_e + wts[j] * self.tenc(xj)
                            tz_f = tz_f + wts[j] * self.fenc(xj)
                    tz = (1.0 - a_fix) * tz_e + a_fix * tz_f
                elif Wt <= 1:
                    xt = self._gather_lags(idx, extra_off=self.hor)
                    tz = self.tenc(xt)
                else:
                    wts = self.tw_wts
                    acc = torch.zeros(self.bs, self.dz, device=self.device)
                    tmode = mkw.get('tmode', 'trail')
                    half = Wt // 2
                    for j in range(Wt):
                        if tmode == 'center':
                            off_j = self.hor - half + j
                        else:
                            off_j = self.hor - j
                        xj = self._gather_lags(idx, extra_off=off_j)
                        tj = self.tenc(xj)
                        acc = acc + wts[j] * tj
                    tz = acc
                pk = self.net.pred(z)
                loss = F.mse_loss(pk.float(), tz.float())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
        if self.opt_kind == 'muon':
            with torch.no_grad():
                for mp, mb in zip(self.muon_params, self.muon_bufs):
                    g = mp.grad
                    if g is None:
                        continue
                    mb.mul_(self.muon_mom).add_(g, alpha=1.0 - self.muon_mom)
                    u = mb / mb.norm().clamp_min(1e-8)
                    tr = u.size(0) > u.size(1)
                    if tr:
                        u = u.T
                    for _ in range(5):
                        uu = u @ u.T
                        u = 3.4445 * u + (-4.7750 * uu + 2.0315 * (uu @ uu)) @ u
                    if tr:
                        u = u.T
                    scale = 0.2 * (max(u.size(0), u.size(1)) ** 0.5)
                    mp.add_(u, alpha=-self.muon_lr * scale)
                    if self.muon_wd > 0:
                        mp.mul_(1.0 - self.muon_lr * self.muon_wd)
            self.opt.step()
        else:
            self.opt.step()

        with torch.no_grad():
            if m == 'precision_gate':
                rho = float(mkw.get('rho', 0.99))
                with torch.autocast(device_type='cuda', enabled=False):
                    ev = (pk.float().detach() - tz.float().detach()).pow(2).mean(dim=0)
                    # subtract target prediction scale variance effect? track raw residual variance per dim
                    self.net.enc.err_var.mul_(rho).add_(ev, alpha=1.0 - rho)
                    self.tenc.err_var.copy_(self.net.enc.err_var)

            for pt, pe in zip(self.tenc.parameters(), self.net.enc.parameters()):
                pt.mul_(self.ema).add_(pe, alpha=1.0 - self.ema)
            # copy non-parameter buffers directly so online/target share identical state (precision_gate)
            for bn, b in self.net.enc.named_buffers():
                tb = dict(self.tenc.named_buffers())[bn]
                tb.copy_(b)

        self.loss_buf.copy_(loss)

    def _capture(self):
        self.net.train()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.body()
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            self.body()
        torch.cuda.synchronize()

    def step(self, step_idx):
        self.g.replay()
        return float(self.loss_buf.item())

    @torch.no_grad()
    def _encode_eval(self, pos):
        self.net.eval()
        out = []
        for i in range(0, len(pos), 512):
            sub = pos[i:i + 512]
            xb = self._gather_lags(sub)
            out.append(self.net.enc(xb).float())
        self.net.train()
        return torch.cat(out, 0)

    @torch.no_grad()
    def eval_metrics(self):
        w = self.world
        pos = torch.linspace(55000, 62000, 2048, device='cuda').long()
        Z = self._encode_eval(pos)
        Zc = Z - Z.mean(0, keepdim=True)
        A = torch.cat([Zc[:1024], torch.ones(1024, 1, device='cuda')], 1)
        B = torch.cat([Zc[1024:], torch.ones(1024, 1, device='cuda')], 1)
        reg = torch.eye(self.dz + 1, device='cuda') * 5.0
        reg[-1, -1] = 0.0
        M_y = w['M'][pos]
        oh = F.one_hot(M_y, 8).float()
        Wm = torch.linalg.solve(A.T @ A + reg, A.T @ (oh[:1024] - oh[:1024].mean(0)))
        lin_M = float(((B @ Wm).argmax(-1) == M_y[1024:]).float().mean())
        km = KMeans(n_clusters=8, n_init=4, random_state=0).fit_predict(Zc.cpu().numpy())
        ari = float(adjusted_rand_score(M_y.cpu().numpy(), km))

        # Effective rank (spectral entropy of centered Z covariance) and scale diagnostics
        s = torch.linalg.svdvals(Zc)
        p = s.pow(2)
        p = p / p.sum().clamp_min(1e-12)
        erank = float(torch.exp(-(p * (p + 1e-12).log()).sum()))
        z_std = float(Zc.std(0).mean())
        top1_var = float(p[0])

        out = dict(lin_M=round(lin_M, 4), km_ari=round(ari, 4), erank=round(erank, 2),
                   z_std=round(z_std, 4), top1_var=round(top1_var, 4))

        # For routing mechanism also measure direct assignment ARI (argmax router logits on eval window)
        if self.mech == 'prototype_dict':
            with torch.no_grad():
                d = torch.cdist(Z.float(), self.proto_z)
                a = d.argmin(-1)
                out['route_ari_direct'] = round(float(adjusted_rand_score(M_y.cpu().numpy(), a.cpu().numpy())), 4)
                out['route_max_share'] = round(float(torch.bincount(a, minlength=self.Kp).float().max() / len(a)), 4)
        if self.mech == 'hysteretic_routing':
            # average logits over small local window to mimic hysteresis state, and also raw argmax
            r_direct = self.net.router(Z).argmax(-1)
            out['route_ari_direct'] = round(float(adjusted_rand_score(M_y.cpu().numpy(), r_direct.cpu().numpy())), 4)
            out['route_max_share'] = round(float(torch.bincount(r_direct, minlength=int(self.mkw.get('K', 8))).float().max() / len(r_direct)), 4)
        return out

    def run_job(self, T, seed, world_seed=4242, beta=0.05, milestones=()):
        self._reset(seed)
        t0 = time.time()
        trace = {}
        ms_set = set(milestones)
        for t in range(1, T + 1):
            loss_v = self.step(t)
            if t in ms_set:
                m_out = self.eval_metrics()
                m_out['loss'] = round(loss_v, 5)
                trace[str(t)] = m_out
        fin = self.eval_metrics()
        fin['loss'] = round(loss_v, 5)
        return dict(mech=self.mech, kw=self.kw, beta=beta, world_seed=world_seed, T=T, seed=seed,
                    final=fin, trace=trace, sec=round(time.time() - t0, 1))


WORLD_CACHE = {}


def get_world(beta, ws):
    key = (beta, ws)
    if key not in WORLD_CACHE:
        WORLD_CACHE[key] = build_gate_world('cuda', beta=beta, seed=ws)
    return WORLD_CACHE[key]


def run_jobs(jobs, out_path=None, tag='run'):
    """jobs: list of dicts {mech, beta, T, seed, ws(optional), lags(optional), mkw(optional), lr(optional), ema(optional), hor(optional)}"""
    out_path = Path(out_path or OUT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    done = {(r['mech'], r['beta'], r['world_seed'], r['T'], r['seed'], json.dumps(r['kw'], sort_keys=True)) for r in rows}

    for j in jobs:
        mech = j['mech']
        lags = tuple(j.get('lags', (1,)))
        mkw = dict(j.get('mkw', {}))
        lr = float(j.get('lr', 1.5e-3))
        ema = float(j.get('ema', 0.99))
        hor = int(j.get('hor', 4))
        wd = float(j.get('wd', 0.0))
        dz = int(j.get('dz', 64))
        key = (mech, float(j['beta']), int(j.get('ws', 4242)), int(j['T']), int(j['seed']),
               json.dumps(dict(lags=list(lags), dz=dz, hid=256, ema=ema, lr=lr, wd=wd, hor=hor, bs=128, mkw=(dict(mkw, opt_kind=j['opt_kind']) if 'opt_kind' in j else mkw)), sort_keys=True))
        if key in done:
            continue
        w = get_world(float(j['beta']), int(j.get('ws', 4242)))
        mkw_all = dict(mkw)
        if 'opt_kind' in j:
            mkw_all['opt_kind'] = j['opt_kind']
        runner = NovelMechJEPA(w, mech, lags=lags, dz=dz, ema=ema, lr=lr, wd=wd, hor=hor, mkw=mkw_all)
        ms = tuple(x for x in j.get('milestones', ()) if x <= j['T'])
        r = runner.run_job(int(j['T']), int(j['seed']), world_seed=int(j.get('ws', 4242)), beta=float(j['beta']), milestones=ms)
        r['run_tag'] = tag
        rows.append(r)
        done.add(key)
        tmp = out_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
        tmp.replace(out_path)
        f = r['final']
        extra = f" rARI={f['route_ari_direct']:.3f}" if 'route_ari_direct' in f else ''
        print(f"[{tag}] {mech:20s} mkw={json.dumps(mkw, sort_keys=True)[:70]} b={j['beta']} ws={j.get('ws',4242)} T={j['T']} s={j['seed']} "
              f"LM={f['lin_M']:.3f} ARI={f['km_ari']:.3f} er={f['erank']:.1f} top1={f['top1_var']:.2f}{extra} ({r['sec']}s)", flush=True)
