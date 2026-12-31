# -*- coding: utf-8 -*-
"""
Architectural upgrades to endogenous JEPA nucleation.
Constraints (strict):
  - Decoy is ON 100% of the time from step 0; raw observations untouched.
  - Loss is PURE MSE only (no variance/covariance/contrastive/regularization terms).
  - Only model skeleton changes: target normalization head, multi-timescale teacher bank
    (fixed or self-learned mixing weights via the same MSE), multi-scale temporal-difference
    input stem, residual-LN encoder, latent width, prediction horizon.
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
from research.dynamics.action_physics_v2 import EncMLP

import os
OUT_DIR = Path(os.environ.get('JEPA_RESULTS_DIR', str(Path(__file__).resolve().parents[2] / 'results' / 'first_principles')))


class ResEnc(nn.Module):
    def __init__(self, x_dim=128, dz=32, hid=256):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(x_dim, hid), nn.SiLU())
        self.b1 = nn.Sequential(nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU())
        self.b2 = nn.Sequential(nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU())
        self.out = nn.Linear(hid, dz)

    def forward(self, x):
        h = self.inp(x)
        h = h + self.b1(h)
        h = h + self.b2(h)
        return self.out(F.silu(h))


class PreLNResEnc(nn.Module):
    """Minimal residual + pre-LayerNorm encoder: the residual highway protects initial mode-seed features."""

    def __init__(self, x_dim=128, dz=64, hid=256):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(x_dim, hid), nn.SiLU())
        self.l1, self.l2 = nn.Linear(hid, hid), nn.Linear(hid, hid)
        self.n1, self.n2 = nn.LayerNorm(hid), nn.LayerNorm(hid)
        self.out = nn.Linear(hid, dz)

    def forward(self, x):
        h = self.inp(x)
        h = h + F.silu(self.l1(self.n1(h)))
        h = h + F.silu(self.l2(self.n2(h)))
        return self.out(h)


class ArchJEPA:
    def __init__(self, world, name, ema_list=(0.9995,), norm_tgt='none', norm_pred='none',
                 obs_mode='raw', dz=32, enc_type='mlp', learn_w=False, w_init=None,
                 w_lr=5e-3, lr=1.5e-3, hor=4, ctx=1, lag=4):
        self.world = world
        self.name = name
        self.device = torch.device('cuda')
        self.hor = hor
        self.ctx = ctx
        self.lag = lag
        self.dz = dz
        self.norm_tgt = norm_tgt
        self.norm_pred = norm_pred
        self.obs_mode = obs_mode
        self.enc_type = enc_type
        self.learn_w = learn_w
        self.w_lr = w_lr if learn_w else 0.0
        self.K = len(ema_list)
        self.ema_list = tuple(ema_list)
        self.bs = 128
        self.in_dim = 128 * ctx if obs_mode == 'raw' else 128 * 5
        self.ctx_offsets = -torch.arange(ctx, device=self.device) * lag

        torch.manual_seed(777)
        self.enc = self._make_enc()
        self.tencs = nn.ModuleList([self._make_enc() for _ in range(self.K)])
        for tenc in self.tencs:
            for p in tenc.parameters():
                p.requires_grad_(False)
        self.pred = nn.Sequential(nn.Linear(dz, 256), nn.SiLU(), nn.Linear(256, dz)).to(self.device)
        self.w_logit = nn.Parameter(torch.zeros(self.K, device=self.device))
        self.w_fixed = torch.softmax(torch.tensor(w_init if w_init is not None else [0.0] * self.K,
                                                dtype=torch.float32, device=self.device), dim=0)

        params_enc_pred = (list(self.enc.parameters()) + list(self.pred.parameters()))
        self.opt = torch.optim.AdamW([
            {'params': params_enc_pred, 'lr': lr, 'weight_decay': 1e-4},
            {'params': [self.w_logit], 'lr': self.w_lr, 'weight_decay': 0.0},
        ], capturable=True, foreach=True)
        self.ema_d = torch.tensor(ema_list, dtype=torch.float32, device=self.device)
        self.ema_o = 1.0 - self.ema_d
        self.step_buf = torch.zeros((), dtype=torch.long, device=self.device)
        self.arange_bs = torch.arange(self.bs, device=self.device)
        self.perm_idx = torch.randperm(39000, device=self.device) + 3000
        self._capture()

    def _make_enc(self):
        if self.enc_type == 'res':
            return ResEnc(x_dim=self.in_dim, dz=self.dz).to(self.device)
        if self.enc_type == 'res_preln':
            return PreLNResEnc(x_dim=self.in_dim, dz=self.dz).to(self.device)
        return EncMLP(x_dim=self.in_dim, dz=self.dz, hid=256).to(self.device)

    def frame(self, t_idx):
        w = self.world
        return w['base_x'][t_idx] + w['eps'][t_idx] + w['spikes'][t_idx]

    def get_obs(self, idx):
        if self.obs_mode == 'raw':
            parts = [self.frame(idx + off) for off in self.ctx_offsets]
            return torch.cat(parts, dim=-1)
        x0 = self.frame(idx)
        x4 = self.frame(idx - 4)
        x16 = self.frame(idx - 16)
        return torch.cat([x0, x4, x16, x0 - x4, x0 - x16], dim=-1)

    def _nt(self, z):
        if self.norm_tgt == 'ln':
            return F.layer_norm(z, (z.shape[-1],))
        if self.norm_tgt == 'l2':
            return F.normalize(z, dim=-1) * math.sqrt(z.shape[-1])
        return z

    def _np(self, z):
        if self.norm_pred == 'ln':
            return F.layer_norm(z, (z.shape[-1],))
        if self.norm_pred == 'l2':
            return F.normalize(z, dim=-1) * math.sqrt(z.shape[-1])
        return z

    def body(self):
        self.opt.zero_grad(set_to_none=False)
        raw_pos = (self.step_buf * self.bs + self.arange_bs) % 38000
        idx = self.perm_idx[raw_pos]
        x0 = self.get_obs(idx)
        xt = self.get_obs(idx + self.hor)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z = self.enc(x0)
            out = self._np(self.pred(z).float())
            tks = torch.stack([self._nt(tenc(xt).float()) for tenc in self.tencs], dim=0)
        w = torch.softmax(self.w_logit, dim=0) if self.learn_w else self.w_fixed
        tgt = (w[:, None, None] * tks).sum(dim=0)
        loss = F.mse_loss(out, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.opt.param_groups[0]['params']) + [self.w_logit], 2.0, foreach=True)
        self.opt.step()
        with torch.no_grad():
            for k in range(self.K):
                for pt, pe in zip(self.tencs[k].parameters(), self.enc.parameters()):
                    pt.mul_(self.ema_d[k]).addcmul_(pe, self.ema_o[k], value=1.0)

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
    def _eval(self, n=2048, do_km=True):
        self.enc.eval()
        w = self.world
        pos = torch.linspace(55000, 62000, n, device='cuda').long()
        Z = self.enc(self.get_obs(pos)).float()
        Zc = Z - Z.mean(0, keepdim=True)
        half = n // 2
        A = torch.cat([Zc[:half], torch.ones(half, 1, device='cuda')], 1)
        B = torch.cat([Zc[half:], torch.ones(n - half, 1, device='cuda')], 1)
        reg = torch.eye(self.dz + 1, device='cuda') * 5.0
        reg[-1, -1] = 0.0
        M_y = w['M'][pos]
        oh = F.one_hot(M_y, 8).float()
        Wm = torch.linalg.solve(A.T @ A + reg, A.T @ (oh[:half] - oh[:half].mean(0)))
        lin_M = float(((B @ Wm).argmax(-1) == M_y[half:]).float().mean())
        out = dict(lin_M=round(lin_M, 4))
        if do_km:
            km = KMeans(n_clusters=8, n_init=4, random_state=0).fit_predict(Zc.cpu().numpy())
            out['km_ari'] = round(adjusted_rand_score(M_y.cpu().numpy(), km), 3)
            Yd = w['D'][pos]
            yd_m = Yd[:half].mean(0)
            Wd = torch.linalg.solve(A.T @ A + reg, A.T @ (Yd[:half] - yd_m))
            pd = B @ Wd + yd_m
            out['R2_D'] = round(float((1 - (Yd[half:] - pd).pow(2).mean(0) / Yd[half:].var(0).clamp_min(1e-8)).mean()), 3)
        return out

    def run_job(self, T, seed, milestones=()):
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
        self.enc.train(); self.pred.train()
        t0 = time.time()
        w_trace = {}
        mset = set(milestones)
        trace = {}
        for s in range(1, T + 1):
            self.step_buf.fill_(s - 1)
            self.g.replay()
            if s in mset:
                w_trace[s] = [round(float(v), 3) for v in torch.softmax(self.w_logit, dim=0).tolist()] if self.learn_w else None
                if milestones:
                    e = self._eval(n=1024, do_km=True)
                    trace[s] = (e['lin_M'], e.get('km_ari', 0.0))
        torch.cuda.synchronize()
        e = self._eval(n=4096, do_km=True)
        e.update(name=self.name, T=T, seed=seed, sec=round(time.time() - t0, 2), w_trace=w_trace)
        if trace:
            e['trace'] = trace
        return e


CONFIGS = {
    # single slow-EMA baselines (T=4000 reference; long-run reference from earlier work)
    'slow_e0999':       dict(ema_list=(0.999,)),
    'slow_e09995':      dict(ema_list=(0.9995,)),
    # 1) output normalization head (kill decoy variance monopoly in MSE)
    'tgt_ln':           dict(ema_list=(0.9995,), norm_tgt='ln'),
    'both_ln':          dict(ema_list=(0.9995,), norm_tgt='ln', norm_pred='ln'),
    'both_l2':          dict(ema_list=(0.9995,), norm_tgt='l2', norm_pred='l2'),
    'fast_ln_both':     dict(ema_list=(0.99,), norm_tgt='ln', norm_pred='ln'),
    'fast_e0999_ln':    dict(ema_list=(0.999,), norm_tgt='ln', norm_pred='ln'),
    # 2) multi-timescale teacher bank (replace hand-picked single EMA)
    'bank_fixed':       dict(ema_list=(0.99, 0.999, 0.9998, 1.0)),
    'bank_learnw':      dict(ema_list=(0.99, 0.999, 0.9998, 1.0), learn_w=True),
    'bank_learnw_ln':   dict(ema_list=(0.99, 0.999, 0.9998, 1.0), learn_w=True, norm_tgt='ln'),
    'bank_lw_bothln':   dict(ema_list=(0.99, 0.999, 0.9998, 1.0), learn_w=True, norm_tgt='ln', norm_pred='ln'),
    'bank3_lw_bothln':  dict(ema_list=(0.999, 0.9997, 1.0), learn_w=True, norm_tgt='ln', norm_pred='ln'),
    # 3) multi-scale temporal-difference input stem (expose angular frequency directly)
    'tdiff_slow':       dict(ema_list=(0.9995,), obs_mode='tdiff'),
    'tdiff_bothln':     dict(ema_list=(0.9995,), obs_mode='tdiff', norm_tgt='ln', norm_pred='ln'),
    'tdiff_bank_lw':    dict(ema_list=(0.99, 0.999, 0.9998, 1.0), obs_mode='tdiff', learn_w=True),
    'tdiff_bank_lnb':   dict(ema_list=(0.99, 0.999, 0.9998, 1.0), obs_mode='tdiff', learn_w=True, norm_tgt='ln', norm_pred='ln'),
    # 4) skeleton capacity / residual-LN / horizon structure
    'res_slow':         dict(ema_list=(0.9995,), enc_type='res'),
    'res_bothln':       dict(ema_list=(0.9995,), enc_type='res', norm_tgt='ln', norm_pred='ln'),
    'dz64_slow':        dict(ema_list=(0.9995,), dz=64),
    'dz64_bank_lnb':    dict(ema_list=(0.99, 0.999, 0.9998, 1.0), dz=64, learn_w=True, norm_tgt='ln', norm_pred='ln'),
    'hor16_bank_lnb':   dict(ema_list=(0.99, 0.999, 0.9998, 1.0), hor=16, learn_w=True, norm_tgt='ln', norm_pred='ln'),
    'hor32_slow_ln':    dict(ema_list=(0.9995,), hor=32, norm_tgt='ln'),
}


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    out_path = OUT_DIR / 'fp_arch_v1_wave1.json'
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    done = {(r['name'], r['beta'], r['T'], r['seed']) for r in rows}
    betas = [0.05, 0.1]
    T = 4000
    seeds = [0, 1, 2, 3]
    worlds = {b: build_gate_world('cuda', beta=b) for b in betas}

    for cname, kw in CONFIGS.items():
        grps = {b: ArchJEPA(worlds[b], cname, **kw) for b in betas}
        for b in betas:
            for seed in seeds:
                if (cname, b, T, seed) in done:
                    continue
                r = grps[b].run_job(T, seed, milestones=(200, 1000, 2000, 4000))
                r['beta'] = b
                r['kw'] = {k: v for k, v in kw.items()}
                rows.append(r)
                done.add((cname, b, T, seed))
                tmp = out_path.with_suffix('.tmp')
                tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
                tmp.replace(out_path)
        for b in betas:
            sub = [r for r in rows if r['name'] == cname and r['beta'] == b and r['T'] == T]
            ml = sum(x['lin_M'] for x in sub) / len(sub)
            ma = sum(x['km_ari'] for x in sub) / len(sub)
            mD = sum(x['R2_D'] for x in sub) / len(sub)
            print(f"{cname:20s} beta={b:.2f} T={T} linM={ml:.3f} ARI={ma:.3f} R2D={mD:.3f} "
                  f"lms={[x['lin_M'] for x in sub]} aris={[x['km_ari'] for x in sub]}", flush=True)


if __name__ == '__main__':
    main()
