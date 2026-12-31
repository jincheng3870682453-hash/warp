"""Stage 3: Pursue weak signals directly (label-free), plus observability control.

Tests three label-free mechanisms that force weak information into z:
  1. Variance-weighted MSE (w_mse): error on each latent dim is divided by that
     dim's batch variance -> weak (small-amplitude) dimensions get large weights.
  2. Decorrelation + variance floor (decorr): penalize off-diagonal cross-correlation
     between latent dims and hinge each dim's std below v_floor -> prevents all 32
     dims from replicating the same 4-dim loud decoy; forces new independent info.
  3. Velocity/angular-frequency auxiliary head (vel_aux): predict short-horizon
     displacement (z_{t+4} - z_t)/4 from z_t -> z must carry instantaneous speed
     (discrete modes modulate oscillator angular frequency).

Crucial control: n_hist=1 (single frame) vs n_hist=3 (past frames at t, t-3, t-6).
Distinguishes 'lazy objective' from 'discrete mode invisible in a single frame'.
"""
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from research.dynamics.first_principles_jepa import build_world, OUT_DIR


import copy


class S3Model(nn.Module):
    def __init__(self, dz=32, hid=256):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(3 * 128, hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.SiLU(),
            nn.Linear(hid, dz),
        )
        self.tenc = copy.deepcopy(self.enc)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        self.pred = nn.Sequential(nn.Linear(dz, hid), nn.SiLU(), nn.Linear(hid, dz))
        self.vel = nn.Linear(dz, dz)


class S3Engine:
    MODES = ['mse', 'w_mse', 'decorr', 'pauli', 'decorr_pauli', 'w_mse_pauli', 'vel_aux']

    def __init__(self, world, device='cuda', dz=32, bs=128):
        self.device = torch.device(device)
        self.dz, self.bs = dz, bs
        self.world = world
        torch.manual_seed(123)
        self.model = S3Model(dz=dz, hid=256).to(self.device)
        self.opt = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=1.5e-3, weight_decay=1e-4, capturable=True, foreach=True)

        self.w1 = torch.zeros((), device=self.device)   # d0 for pauli / w_c for decorr
        self.ema_d = torch.full((), 0.99, device=self.device)
        self.ema_inv = torch.full((), 0.01, device=self.device)
        self.hist_on = torch.zeros((), device=self.device)
        self.hor_buf = torch.ones((), dtype=torch.long, device=self.device)
        self.step_buf = torch.zeros((), dtype=torch.long, device=self.device)
        self.arange_bs = torch.arange(bs, device=self.device)
        self.perm_idx = torch.randperm(44000, device=self.device) + 100  # safe margin for t-6

        self.graphs = {}
        self._capture_all()

    def _frame(self, idx):
        w = self.world
        return w['base_x'][idx] + w['eps'][idx] + w['spikes'][idx]  # T = 1.0

    def _win(self, idx):
        x0 = self._frame(idx)
        x1 = self._frame(idx - 3) * self.hist_on
        x2 = self._frame(idx - 6) * self.hist_on
        return torch.cat([x0, x1, x2], dim=-1)

    def _loss_for(self, mode):
        w = self.world
        raw_pos = (self.step_buf * self.bs + self.arange_bs) % 44000
        idx = self.perm_idx[raw_pos]
        x_in = self._win(idx)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z = self.model.enc(x_in)
        zf = z.float()
        zc = zf - zf.mean(0, keepdim=True)
        zvar = zc.pow(2).mean(0)  # per-dim variance

        tidx = (idx + self.hor_buf) % (w['base_x'].shape[0] - 100)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            tgt = self.model.tenc(self._win(tidx))
            out = self.model.pred(z)
        tgt_f = tgt.float().detach()
        err2 = (out.float() - tgt_f).pow(2)
        mse = err2.mean()

        if mode == 'mse':
            loss = mse
        elif mode == 'w_mse':
            # inverse per-dim variance weighting: weak dims get bigger weight
            tvar = (tgt_f - tgt_f.mean(0, keepdim=True)).pow(2).mean(0).detach()
            loss = (err2.mean(0) / tvar.clamp_min(0.05)).mean()
        elif mode in ('decorr', 'decorr_pauli'):
            w_c = self.w1
            # cross-correlation off-diagonal penalty
            std = zvar.sqrt().clamp_min(1e-4)
            corr = (zc.T @ zc) / (self.bs * std[:, None] * std[None, :])
            off = corr - torch.eye(self.dz, device=self.device)
            decorr = (off * off).sum() / (self.dz * (self.dz - 1))
            # variance floor: every dim must have std >= v_floor=0.8 (no tiny dead dims)
            floor = F.relu(0.8 - std).pow(2).mean()
            loss = mse + w_c * decorr + 2.0 * floor
            if mode == 'decorr_pauli':
                d0 = 10.0
                d = torch.cdist(zf, zf) + torch.eye(self.bs, device=self.device) * d0
                loss = loss + 5.0 * F.relu(d0 - d).pow(2).mean() + 0.01 * zf.pow(2).mean()
        elif mode in ('pauli', 'w_mse_pauli'):
            d0 = self.w1
            d = torch.cdist(zf, zf) + torch.eye(self.bs, device=self.device) * d0
            pk = 5.0 * F.relu(d0 - d).pow(2).mean() + 0.01 * zf.pow(2).mean()
            if mode == 'pauli':
                loss = mse + pk
            else:
                tvar = (tgt_f - tgt_f.mean(0, keepdim=True)).pow(2).mean(0).detach()
                loss = (err2.mean(0) / tvar.clamp_min(0.05)).mean() + pk
        elif mode == 'vel_aux':
            # velocity = (z_{t+4} - z_t)/4 predicted from z_t; target also encoded by tenc
            vidx = (idx + 4) % (w['base_x'].shape[0] - 100)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                zv = self.model.tenc(self._win(vidx))
                vp = self.model.vel(z)
            v_tgt = ((zv.float().detach() - zf.detach()) / 4.0)
            loss = mse + 8.0 * F.mse_loss(vp.float(), v_tgt)
        else:
            raise ValueError(mode)
        return loss

    def _body(self, mode):
        self.opt.zero_grad(set_to_none=False)
        loss = self._loss_for(mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad], 2.0, foreach=True)
        self.opt.step()
        with torch.no_grad():
            ps_e = list(self.model.enc.parameters())
            ps_t = list(self.model.tenc.parameters())
            torch._foreach_mul_(ps_t, self.ema_d)
            for pt, pe in zip(ps_t, ps_e):
                pt.addcmul_(pe, self.ema_inv, value=1.0)
        return loss

    def _capture_all(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        for mode in self.MODES:
            self.w1.fill_(10.0)
            with torch.cuda.stream(s):
                for _ in range(5):
                    self._body(mode)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._body(mode)
            self.graphs[mode] = g
        torch.cuda.synchronize()

    def reset_state(self, init_seed=0):
        torch.manual_seed(init_seed)
        fresh = S3Model(dz=self.dz, hid=256)
        self.model.load_state_dict(fresh.state_dict())
        del fresh
        enc_layers = [m for m in self.model.enc.modules() if isinstance(m, nn.Linear)]
        tenc_layers = [m for m in self.model.tenc.modules() if isinstance(m, nn.Linear)]
        for tl, el in zip(tenc_layers, enc_layers):
            for tp, ep in zip(tl.parameters(), el.parameters()):
                tp.data.copy_(ep.data)
        for p in self.opt.param_groups[0]['params']:
            st = self.opt.state[p]
            if st:
                st['exp_avg'].zero_()
                st['exp_avg_sq'].zero_()
                st['step'].zero_()

    @torch.no_grad()
    def xray_eval(self, hist_on):
        self.model.eval()
        N = 4096
        pos = torch.linspace(55000, 62000, N, device=self.device).long()
        self.hist_on.fill_(hist_on)
        Z = self.model.enc(self._win(pos)).float()
        Zc = Z - Z.mean(0, keepdim=True)

        def ridge_r2(Y):
            Yc = Y.float() - Y.float().mean(0, keepdim=True)
            A = torch.cat([Zc, torch.ones(N, 1, device=self.device)], dim=1)
            reg = 5.0 * torch.eye(A.shape[1], device=self.device)
            reg[-1, -1] = 0.0
            Wm = torch.linalg.solve(A.T @ A + reg, A.T @ Yc)
            return (1.0 - (Yc - A @ Wm).pow(2).sum(0) / Yc.pow(2).sum(0).clamp_min(1e-6)).clamp(-1, 1)

        r2_S_all = ridge_r2(self.world['S'][pos])
        r2_osc = [round(float(r2_S_all[2 * j:2 * j + 2].mean()), 3) for j in range(3)]
        r2_D = float(ridge_r2(self.world['D'][pos]).mean())
        M_y = self.world['M'][pos]
        oh_M = F.one_hot(M_y, 8).float()
        half = N // 2
        A_lin = torch.cat([Zc[:half], torch.ones(half, 1, device=self.device)], dim=1)
        A_te = torch.cat([Zc[half:], torch.ones(N - half, 1, device=self.device)], dim=1)
        reg_l = 5.0 * torch.eye(A_lin.shape[1], device=self.device)
        reg_l[-1, -1] = 0.0
        Wm_l = torch.linalg.solve(A_lin.T @ A_lin + reg_l, A_lin.T @ oh_M[:half])
        lin_M = float(((A_te @ Wm_l).argmax(-1) == M_y[half:]).float().mean())

        Zn = (Z - Z.mean(0)) / Z.std(0).clamp_min(1e-4)
        dist = torch.cdist(Zn, Zn)
        dist.fill_diagonal_(1e9)
        knn_M = float((M_y[dist.topk(15, largest=False).indices] == M_y.unsqueeze(1)).float().mean())

        sv = torch.linalg.svdvals(Zc)
        p = sv / sv.sum().clamp_min(1e-8)
        erank = float(torch.exp(-(p * (p.clamp_min(1e-12)).log()).sum()))
        return dict(R2_S=round(float(r2_S_all.mean()), 4), r2_osc=r2_osc,
                    R2_decoy=round(r2_D, 4), lin_M=round(lin_M, 4),
                    knn_M=round(knn_M, 4), erank=round(erank, 2))

    def run_job(self, cfg, steps=4000, seed=0):
        self.reset_state(init_seed=1000 * seed + 303)
        mode = cfg['mode']
        hist = float(cfg.get('hist', 0))
        self.hist_on.fill_(hist)
        ema = float(cfg.get('ema', 0.99))
        self.ema_d.fill_(ema)
        self.ema_inv.fill_(1.0 - ema)
        self.hor_buf.fill_(int(cfg.get('K', 1)))
        w1_val = float(cfg.get('w1', 10.0))
        self.model.train()
        t0 = time.time()
        g = self.graphs[mode]
        for step in range(steps):
            self.step_buf.fill_(step)
            self.w1.fill_(w1_val)
            g.replay()
        torch.cuda.synchronize()
        res = self.xray_eval(hist)
        res.update(name=cfg['name'], seed=seed, mode=mode, hist=int(hist), sec=round(time.time() - t0, 2))
        return res


def s3_configs():
    C = []
    def add(name, mode, hist=0, **kw):
        C.append(dict(name=name, mode=mode, hist=hist, **kw))
    # Observability baseline: how much does 3-frame context alone help?
    add('B0_bare_h1', 'mse', hist=0)
    add('B1_bare_h3', 'mse', hist=1)

    # Weak-signal pursuit 1: inverse-variance weighted MSE
    add('W1_wmse_h1', 'w_mse', hist=0)
    add('W2_wmse_h3', 'w_mse', hist=1)

    # Weak-signal pursuit 2: decorrelation + variance floor (no label, no repulsion)
    add('W3_decorr_c2_h1', 'decorr', hist=0, w1=2.0)
    add('W4_decorr_c10_h1', 'decorr', hist=0, w1=10.0)
    add('W5_decorr_c10_h3', 'decorr', hist=1, w1=10.0)

    # Velocity / angular frequency auxiliary head
    add('V1_velaux_h1', 'vel_aux', hist=0)
    add('V2_velaux_h3', 'vel_aux', hist=1)

    # Combinations with our Pauli pressure mechanism (d0 in 10.5~12 sweet spot)
    add('P1_pauli_d11_h1_ref', 'pauli', hist=0, w1=11.0)
    add('P2_pauli_d11_h3', 'pauli', hist=1, w1=11.0)
    add('CP1_wmse_pauli_d11_h1', 'w_mse_pauli', hist=0, w1=11.0)
    add('CP2_wmse_pauli_d11_h3', 'w_mse_pauli', hist=1, w1=11.0)
    add('CP3_decorr10_pauli_h1', 'decorr_pauli', hist=0, w1=10.0)
    add('CP4_decorr10_pauli_h3', 'decorr_pauli', hist=1, w1=10.0)
    return C


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    world = build_world('cuda')
    eng = S3Engine(world)
    out = OUT_DIR / 'fp_stage3_s4000.json'
    rows = json.loads(out.read_text(encoding='utf-8')) if out.exists() else []
    done = {(r['name'], r['seed']) for r in rows}
    for cfg in s3_configs():
        for s in range(4):
            if (cfg['name'], s) in done:
                continue
            r = eng.run_job(cfg, steps=4000, seed=s)
            rows.append(r)
            out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
            print(f"S3 {r['name']:24s} s{s} ({r['sec']}s) R2_S={r['R2_S']:.3f} osc={r['r2_osc']} "
                  f"linM={r['lin_M']:.3f} knnM={r['knn_M']:.3f} R2dec={r['R2_decoy']:.3f} erank={r['erank']}", flush=True)


if __name__ == '__main__':
    main()
