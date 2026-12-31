# -*- coding: utf-8 -*-
"""UltimateResJEPA: unified residual bootstrap JEPA combining three verified ingredients.

1. Dual-stream Pre-LN residual encoder (raw stream + dense-history stream, latent sum).
2. Multi-horizon pure MSE prediction heads (no contrastive or variance regularizer).
3. Optional internal self-correction anchor (post-crystallization snapshot reference with
   small direct or Procrustes-aligned auxiliary MSE, label-free, decoy always on).
"""
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from research.dynamics.mode_gate_phase_transition import build_gate_world

import os

_REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get('ULT_OUT', str(_REPO_ROOT / 'results' / 'first_principles' / 'ultimate_res_jepa_results.json')))


class PreLNBlock(nn.Module):
    def __init__(self, hid):
        super().__init__()
        self.l = nn.Linear(hid, hid)
        self.n = nn.LayerNorm(hid)

    def forward(self, h):
        return h + F.silu(self.l(self.n(h)))


class ResTrunk(nn.Module):
    def __init__(self, in_dim, dz=64, hid=256, n_blocks=2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hid), nn.SiLU())
        self.blocks = nn.ModuleList([PreLNBlock(hid) for _ in range(n_blocks)])
        self.out = nn.Linear(hid, dz)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return self.out(h)


class DualStreamEnc(nn.Module):
    """Raw branch x_t plus dense-history branch; fused by latent sum or weighted input sum."""

    def __init__(self, lags=(1, 2, 3, 4, 5, 6, 7, 8), dz=64, hid=256, n_blocks=2, fusion='latent_sum'):
        super().__init__()
        self.lags = tuple(lags)
        self.fusion = fusion
        in_c = 128 * len(self.lags)
        if fusion == 'latent_sum':
            self.trunk_r = ResTrunk(128, dz, hid, n_blocks)
            self.trunk_c = ResTrunk(in_c, dz, hid, n_blocks) if len(self.lags) > 0 else None
        else:
            self.inp_a = nn.Sequential(nn.Linear(128, hid), nn.SiLU())
            self.inp_b = nn.Sequential(nn.Linear(in_c, hid), nn.SiLU()) if len(self.lags) > 0 else None
            self.blocks = nn.ModuleList([PreLNBlock(hid) for _ in range(n_blocks)])
            self.out = nn.Linear(hid, dz)

    def encode(self, x_raw, x_hist):
        if self.fusion == 'latent_sum':
            z = self.trunk_r(x_raw)
            if self.trunk_c is not None:
                z = z + self.trunk_c(x_hist)
            return z
        h = self.inp_a(x_raw)
        if self.inp_b is not None:
            h = h + self.inp_b(x_hist)
        for b in self.blocks:
            h = b(h)
        return self.out(h)

    def forward(self, x_raw, x_hist):
        return self.encode(x_raw, x_hist)


class UltimateResJEPA:
    def __init__(self, world, name, lags=(1, 2, 3, 4, 5, 6, 7, 8), dz=64, hid=256, n_blocks=2,
                 fusion='latent_sum', hors=(1, 4, 16, 64), ema=0.99, lr=2.5e-3, wd=0.0,
                 anchor_mode='none', anchor_lam=0.03, anchor_start=4000, bs=128):
        self.world = world
        self.name = name
        self.device = torch.device('cuda')
        self.lags = tuple(lags)
        self.dz = dz
        self.hors = tuple(hors)
        self.H = len(self.hors)
        self.ema = ema
        self.anchor_mode = anchor_mode
        self.anchor_lam_val = float(anchor_lam)
        self.anchor_start = int(anchor_start)
        self.bs = bs
        self.kw = dict(lags=list(lags), dz=dz, hid=hid, n_blocks=n_blocks, fusion=fusion, hors=list(hors),
                       ema=ema, lr=lr, wd=wd, anchor_mode=anchor_mode, anchor_lam=anchor_lam, anchor_start=anchor_start)

        self.x_all = (world['base_x'] + world['eps'] + world['spikes']).float().contiguous()
        self.lam_buf = torch.zeros((), device=self.device)
        self.R_buf = torch.eye(dz, device=self.device)
        self.loss_log = torch.zeros((), device=self.device)
        self.lr_buf = torch.tensor(float(lr), device=self.device)
        self.ema_d = float(ema)
        self.ema_o = 1.0 - float(ema)
        self.step_buf = torch.zeros((), dtype=torch.long, device=self.device)
        self.arange_bs = torch.arange(bs, device=self.device)

        self.enc = DualStreamEnc(lags, dz, hid, n_blocks, fusion).to(self.device)
        self.tenc = DualStreamEnc(lags, dz, hid, n_blocks, fusion).to(self.device)
        self.enc_ref = DualStreamEnc(lags, dz, hid, n_blocks, fusion).to(self.device)
        for m in (self.tenc, self.enc_ref):
            for p in m.parameters():
                p.requires_grad_(False)
        self.tenc.eval()
        self.enc_ref.eval()

        self.pred = nn.ModuleList([
            nn.Sequential(nn.Linear(dz, 256), nn.SiLU(), nn.Linear(256, dz)).to(self.device)
            for _ in range(self.H)
        ])
        params = list(self.enc.parameters()) + list(self.pred.parameters())
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd, capturable=True, foreach=True)
        for g in self.opt.param_groups:
            g['lr'] = self.lr_buf
        self._capture()

    def _obs(self, idx):
        x_raw = self.x_all[idx]
        if len(self.lags) > 0:
            x_hist = torch.cat([self.x_all[idx - l] for l in self.lags], dim=-1)
        else:
            x_hist = x_raw
        return x_raw, x_hist

    def body(self):
        self.opt.zero_grad(set_to_none=False)
        min_off = max(max(self.lags) if self.lags else 1, max(self.hors))
        idx = torch.randint(min_off + 50, 43000, (self.bs,), device=self.device)
        x0_r, x0_h = self._obs(idx)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z = self.enc(x0_r, x0_h).float()
            loss = torch.zeros((), device=self.device)
            for k, h in enumerate(self.hors):
                xk_r, xk_h = self._obs(idx + h)
                tz = self.tenc(xk_r, xk_h).float()
                pk = self.pred[k](z).float()
                loss = loss + F.mse_loss(pk, tz)
            loss = loss / self.H
            if self.anchor_mode != 'none':
                zr = self.enc_ref(x0_r, x0_h).float()
                if self.anchor_mode == 'procrustes':
                    za_loss = F.mse_loss(z @ self.R_buf, zr)
                else:
                    za_loss = F.mse_loss(z, zr)
                loss = loss + self.lam_buf * za_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.opt.param_groups[0]['params']), 2.0, foreach=True)
        self.opt.step()
        with torch.no_grad():
            self.loss_log.copy_(loss)
            for pt, pe in zip(self.tenc.parameters(), self.enc.parameters()):
                pt.mul_(self.ema_d).add_(pe, alpha=self.ema_o)

    def _capture(self):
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

    @torch.no_grad()
    def _z(self, pos):
        self.enc.eval()
        out = []
        for i in range(0, len(pos), 512):
            sub = pos[i:i + 512]
            xr, xh = self._obs(sub)
            out.append(self.enc(xr, xh).float())
        self.enc.train()
        return torch.cat(out, 0)

    @torch.no_grad()
    def _update_procrustes(self):
        pos = torch.linspace(55000, 62000, 1024, device=self.device).long()
        zr_list = []
        for i in range(0, len(pos), 512):
            xr, xh = self._obs(pos[i:i + 512])
            zr_list.append(self.enc_ref(xr, xh).float())
        za = torch.cat(zr_list, 0)
        z = self._z(pos)
        m = (z.T @ za).float()
        u, _, vh = torch.linalg.svd(m, full_matrices=False)
        self.R_buf.copy_(u @ vh)

    @torch.no_grad()
    def eval_metrics(self, ref_pos=None, Z_ref=None):
        w = self.world
        pos = torch.linspace(55000, 62000, 2048, device='cuda').long()
        Z = self._z(pos)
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
        Yd = w['D'][pos]
        yd_m = Yd[:1024].mean(0)
        Wd = torch.linalg.solve(A.T @ A + reg, A.T @ (Yd[:1024] - yd_m))
        pd = B @ Wd + yd_m
        r2d = float((1 - (Yd[1024:] - pd).pow(2).mean(0) / Yd[1024:].var(0).clamp_min(1e-8)).mean())

        # Label-free geometric drift metrics relative to Z_ref snapshot
        out = dict(lin_M=round(lin_M, 4), km_ari=round(ari, 4), R2_D=round(r2d, 4))
        if Z_ref is not None:
            z1, z2 = Zc - Zc.mean(0), Z_ref - Z_ref.mean(0)
            cka = float(((z1.T @ z2).norm() ** 2) / (((z1.T @ z1).norm() * (z2.T @ z2).norm()).clamp_min(1e-12)))
            zn1 = z1 / z1.norm()
            zn2 = z2 / z2.norm()
            coord_dist = float((zn1 - zn2).norm())
            out['cka_snap'] = round(cka, 4)
            out['coord_dist_snap'] = round(coord_dist, 4)
            out['scale_growth_vs_snap'] = round(float(Z.norm() / Z_ref.norm()), 3)
        # Label-free compactness via own predicted class assignment (1-NN to current ridge-predicted classes)
        pred_cls = (Zc @ Wm[:, :-1]).argmax(-1) if False else (torch.cat([Zc, torch.ones(len(Zc), 1, device='cuda')], 1) @ Wm).argmax(-1)
        intra = torch.stack([(Z[pred_cls == k] - Z[pred_cls == k].mean(0)).norm(dim=-1).mean()
                             if (pred_cls == k).any() else torch.tensor(0.0, device='cuda') for k in range(8)]).mean()
        centers = torch.stack([Z[pred_cls == k].mean(0) if (pred_cls == k).any() else Z.mean(0) for k in range(8)])
        cd = torch.cdist(centers, centers)
        inter = cd[~torch.eye(8, dtype=torch.bool, device=cd.device)].mean().clamp_min(1e-8)
        out['compactness'] = round(float(intra / inter), 4)
        return out

    def run_job(self, T, seed, milestones=()):
        torch.manual_seed(seed * 1000 + 101)
        for m in self.enc.modules():
            if isinstance(m, (nn.Linear, nn.LayerNorm)):
                m.reset_parameters()
        self.tenc.load_state_dict(self.enc.state_dict())
        self.enc_ref.load_state_dict(self.enc.state_dict())
        torch.manual_seed(seed * 1000 + 202)
        for m in self.pred.modules():
            if isinstance(m, nn.Linear):
                m.reset_parameters()
        for st in self.opt.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    v.zero_()
        self.lam_buf.zero_()
        self.R_buf.copy_(torch.eye(self.dz, device=self.device))
        self.loss_log.zero_()
        self.lr_buf.fill_(self.kw['lr'])
        self.anchor_lam = self.anchor_lam_val
        self.enc.train()
        self.pred.train()

        t0 = time.time()
        mset = set(milestones)
        trace = {}
        Z_ref_snap = None
        anchor_active = (self.anchor_mode != 'none')
        snap_step = self.anchor_start
        for s in range(1, T + 1):
            self.step_buf.fill_(s)
            if s == snap_step:
                Z_ref_snap = self._z(torch.linspace(55000, 62000, 2048, device=self.device).long()).clone()
                if anchor_active:
                    self.enc_ref.load_state_dict(self.enc.state_dict())
                    self.lam_buf.fill_(self.anchor_lam_val)
            elif anchor_active and self.anchor_mode == 'procrustes' and s > self.anchor_start and s % 200 == 0:
                self._update_procrustes()
            self.g.replay()
            if s in mset:
                e = self.eval_metrics(Z_ref=Z_ref_snap)
                e['loss'] = round(float(self.loss_log), 5)
                trace[s] = e
        torch.cuda.synchronize()
        return dict(name=self.name, seed=seed, T=T, kw=self.kw, final=trace[max(mset)] if trace else None,
                    trace={str(k): v for k, v in trace.items()}, sec=round(time.time() - t0, 1))


def load_rows():
    return json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else []


def save_rows(rows):
    tmp = OUT.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    tmp.replace(OUT)


def run_batch(tag, name, kw, jobs):
    """jobs: list of (beta, world_seed, T, seed, milestones)."""
    rows = load_rows()
    done = {(r['run_tag'], r['name'], r['beta'], r['world_seed'], r['T'], r['seed']) for r in rows}
    worlds = {}
    grps = {}
    for beta, ws, T, seed, ms in jobs:
        key = (beta, ws)
        if key not in worlds:
            worlds[key] = build_gate_world('cuda', beta=beta, seed=ws)
        if (name, key) not in grps:
            grps[(name, key)] = UltimateResJEPA(worlds[key], name, **kw)
        if (tag, name, beta, ws, T, seed) in done:
            continue
        g = grps[(name, key)]
        r = g.run_job(T, seed, milestones=ms)
        r['run_tag'] = tag
        r['beta'] = beta
        r['world_seed'] = ws
        rows.append(r)
        save_rows(rows)
        f = r['final']
        print(f"[{tag}] {name:24s} b={beta} ws={ws} T={T:6d} s={seed} LM={f['lin_M']:.3f} ARI={f['km_ari']:.3f} "
              f"cpt={f['compactness']} cka={f.get('cka_snap')} ({r['sec']}s)", flush=True)


def main():
    import sys
    phase = sys.argv[1] if len(sys.argv) > 1 else 'all'

    # Candidate A: dual-stream latent sum, hor=4 only (AX s_dense8 pure analog, lr=1.5e-3 wd=1e-4)
    kw_A = dict(lags=(1, 2, 3, 4, 5, 6, 7, 8), dz=64, hors=(4,), ema=0.99, lr=1.5e-3, wd=1e-4, anchor_mode='none')
    # Candidate B: dual-stream latent sum + multi-horizon MSE (WS winning multi-hor + AX clean dual stream)
    kw_B = dict(lags=(1, 2, 3, 4, 5, 6, 7, 8), dz=64, hors=(1, 4, 16, 64), ema=0.99, lr=2.5e-3, wd=0.0, anchor_mode='none')
    # Candidate C: B + internal self-correction anchor (procrustes, starts after crystallization)
    kw_C = dict(kw_B, anchor_mode='procrustes', anchor_lam=0.03, anchor_start=6000)

    if phase in ('all', 'grid'):
        # Cross-world x cross-beta grid at 4 init seeds
        grid_jobs = []
        for beta, T in [(0.1, 4000), (0.05, 4000), (0.03, 8000)]:
            for ws in [4242, 777, 888]:
                for s in [0, 1, 2, 3]:
                    ms = tuple(x for x in (1000, 2000, 4000, 8000) if x <= T)
                    grid_jobs.append((beta, ws, T, s, ms))
        run_batch('grid', 'U_dual', kw_A, grid_jobs)
        run_batch('grid', 'U_dual_mh', kw_B, grid_jobs)
        run_batch('grid', 'U_dual_mh_sc', kw_C, grid_jobs)

        # Extreme weak-signal beta=0.02 tests (T=16000)
        jobs_02 = [(0.02, 4242, 16000, s, (2000, 4000, 8000, 16000)) for s in [0, 1, 2, 3]]
        jobs_02 += [(0.02, 777, 16000, s, (2000, 4000, 8000, 16000)) for s in [0, 1, 2, 3]]
        run_batch('weak02', 'U_dual', kw_A, jobs_02)
        run_batch('weak02', 'U_dual_mh', kw_B, jobs_02)
        run_batch('weak02', 'U_dual_mh_sc', kw_C, jobs_02)

    drift_jobs = []
    for beta, ws in [(0.05, 4242), (0.03, 4242)]:
        for s in [0, 1, 2]:
            ms = (2000, 4000, 6000, 8000, 16000, 32000, 60000, 100000)
            drift_jobs.append((beta, ws, 100000, s, ms))

    if phase == 'drift':
        kw_C_long = dict(kw_B, anchor_mode='procrustes', anchor_lam=0.03, anchor_start=8000)
        run_batch('drift100k', 'U_dual_mh_noanc', kw_B, drift_jobs)
        run_batch('drift100k', 'U_dual_mh_sc8k', kw_C_long, drift_jobs)

    if phase == 'drift_a':
        ms_a = (2000, 4000, 6000, 8000, 16000, 32000, 60000, 100000)
        drift_jobs_a = [(0.05, 4242, 100000, s, ms_a) for s in (0, 1, 2, 3)]
        kw_A_sc = dict(kw_A, anchor_mode='procrustes', anchor_lam=0.03, anchor_start=8000)
        run_batch('drift100k_A', 'U_dual_noanc', kw_A, drift_jobs_a)
        run_batch('drift100k_A', 'U_dual_sc8k', kw_A_sc, drift_jobs_a)

    if phase == 'grid_a':
        grid_jobs_a = []
        for beta, T in [(0.1, 4000), (0.05, 4000), (0.03, 8000)]:
            for ws in [4242, 777, 888]:
                for s in [0, 1, 2, 3]:
                    ms = tuple(x for x in (1000, 2000, 4000, 8000) if x <= T)
                    grid_jobs_a.append((beta, ws, T, s, ms))
        jobs_02_a = [(0.02, 4242, 16000, s, (2000, 4000, 8000, 16000)) for s in [0, 1, 2, 3]]
        jobs_02_a += [(0.02, 777, 16000, s, (2000, 4000, 8000, 16000)) for s in [0, 1, 2, 3]]
        run_batch('grid', 'U_dual', kw_A, grid_jobs_a)
        run_batch('weak02', 'U_dual', kw_A, jobs_02_a)

    if phase == 'drift_mh_sc':
        kw_C_long = dict(kw_B, anchor_mode='procrustes', anchor_lam=0.03, anchor_start=8000)
        run_batch('drift100k', 'U_dual_mh_sc8k', kw_C_long, drift_jobs)

    if phase == 'grid_mh_only':
        grid_jobs = []
        for beta, T in [(0.1, 4000), (0.05, 4000), (0.03, 8000)]:
            for ws in [4242, 777, 888]:
                for s in [0, 1, 2, 3]:
                    ms = tuple(x for x in (1000, 2000, 4000, 8000) if x <= T)
                    grid_jobs.append((beta, ws, T, s, ms))
        jobs_02 = [(0.02, 4242, 16000, s, (2000, 4000, 8000, 16000)) for s in [0, 1, 2, 3]]
        jobs_02 += [(0.02, 777, 16000, s, (2000, 4000, 8000, 16000)) for s in [0, 1, 2, 3]]
        run_batch('grid', 'U_dual_mh', kw_B, grid_jobs)
        run_batch('grid', 'U_dual_mh_sc', kw_C, grid_jobs)
        run_batch('weak02', 'U_dual_mh', kw_B, jobs_02)
        run_batch('weak02', 'U_dual_mh_sc', kw_C, jobs_02)


if __name__ == '__main__':
    main()
