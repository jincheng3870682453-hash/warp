# -*- coding: utf-8 -*-
"""
ws_core: Fast batched multi-horizon weak-signal JEPA lab.
- Decoy 100% ON, raw obs untouched: x = base_x + eps + spikes.
- PURE MSE only; independent per-horizon prediction heads via bmm (mathematically == ModuleList).
- Training indices in [t_lo, t_hi) = [2000, 44000), disjoint from eval pos in [55000, 62000].
"""
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

import os
OUT_PATH = Path(os.environ.get('JEPA_RESULTS_DIR', str(Path(__file__).resolve().parents[2] / 'results' / 'first_principles'))) / 'ws_results.json'


class PreLNBlock(nn.Module):
    def __init__(self, hid):
        super().__init__()
        self.l = nn.Linear(hid, hid)
        self.n = nn.LayerNorm(hid)

    def forward(self, h):
        return h + F.silu(self.l(self.n(h)))


class WSEnc(nn.Module):
    def __init__(self, in_dim=128, dz=64, hid=256, n_blocks=2, arch='preln'):
        super().__init__()
        self.arch = arch
        if arch == 'dual':
            self.inp_a = nn.Sequential(nn.Linear(128, hid), nn.SiLU())
            self.inp_b = nn.Sequential(nn.Linear(in_dim, hid), nn.SiLU())
        else:
            self.inp = nn.Sequential(nn.Linear(in_dim, hid), nn.SiLU())
        self.blocks = nn.ModuleList([PreLNBlock(hid) for _ in range(n_blocks)])
        self.out = nn.Linear(hid, dz)

    def forward(self, x):
        if self.arch == 'dual':
            h = self.inp_a(x[..., :128]) + self.inp_b(x)
        else:
            h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        return self.out(h)


def make_obs_fn(world, ctx=1, lag=8, obs_mode='uniform', pools=(4, 16, 48)):
    offsets = [-i * lag for i in range(ctx)]
    # precompute full raw observation once (base_x + eps + spikes, decoy 100% ON)
    x_all = (world['base_x'] + world['eps'] + world['spikes']).contiguous()

    if obs_mode == 'msavg':
        # O(1) boxcar mean via GPU prefix sum: mean of x[idx-p+1 .. idx]
        cs = torch.cat([torch.zeros(1, x_all.shape[1], device=x_all.device), x_all.cumsum(0, dtype=torch.float32)], dim=0).contiguous()

        def obs(idx):
            parts = [x_all[idx]]
            for p in pools:
                acc = (cs[idx + 1] - cs[idx + 1 - p]) / float(p)
                parts.append(acc)
            return torch.cat(parts, dim=-1)
        obs.in_dim = 128 * (1 + len(pools))
        return obs

    def obs(idx):
        return torch.cat([x_all[idx + o] for o in offsets], dim=-1)
    obs.in_dim = 128 * ctx
    return obs


class WSJEPA:
    def __init__(self, world, dz=64, hid=256, n_blocks=2, arch='preln',
                 ctx=1, lag=8, hor=4, multi_hor=None, hor_weights=None,
                 lr=1.5e-3, weight_decay=1e-4, bs=128,
                 ema=0.99, ema_schedule=None, lr_schedule='const', warmup=300,
                 t_lo=2000, t_hi=44000, pred_hid=256, obs_mode='uniform', pools=(4, 16, 48)):
        self.world = world
        self.device = torch.device('cuda')
        self.dz = dz
        self.ctx = ctx
        self.lag = lag
        self.bs = bs
        self.hor_list = tuple(multi_hor) if multi_hor is not None else (hor,)
        self.H = len(self.hor_list)
        self.hor_weights = list(hor_weights) if hor_weights is not None else [1.0 / self.H] * self.H
        wsum = sum(self.hor_weights)
        self.hor_w_t = torch.tensor([w / wsum for w in self.hor_weights], device=self.device)
        self.lr0 = lr
        self.wd = weight_decay
        self.ema0 = ema
        self.ema_schedule = ema_schedule
        self.lr_schedule = lr_schedule
        self.warmup = warmup
        # ensure negative lag indices never go below 0
        min_idx_offset = max(max(pools) if obs_mode == 'msavg' else (ctx - 1) * lag, 1)
        t_lo = max(t_lo, min_idx_offset + 50)
        self.t_lo, self.t_hi = t_lo, t_hi

        self.obs = make_obs_fn(world, ctx, lag, obs_mode=obs_mode, pools=pools)
        self.in_dim = self.obs.in_dim
        torch.manual_seed(777)
        self.enc = WSEnc(self.in_dim, dz, hid, n_blocks, arch).to(self.device)
        self.tenc = copy.deepcopy(self.enc)
        for p in self.tenc.parameters():
            p.requires_grad_(False)

        # Batched independent prediction heads (parameters per head are separate)
        self.pw1 = nn.Parameter(torch.empty(self.H, dz, pred_hid, device=self.device))
        self.pb1 = nn.Parameter(torch.empty(self.H, 1, pred_hid, device=self.device))
        self.pw2 = nn.Parameter(torch.empty(self.H, pred_hid, dz, device=self.device))
        self.pb2 = nn.Parameter(torch.empty(self.H, 1, dz, device=self.device))

        self.params = list(self.enc.parameters()) + [self.pw1, self.pb1, self.pw2, self.pb2]
        self.tp = list(self.tenc.parameters())
        self.ep = list(self.enc.parameters())
        ema_init = ema if ema_schedule is None else ema_schedule[0]
        self.ema_d = torch.tensor(float(ema_init), device=self.device)
        self.ema_o = torch.tensor(float(1.0 - ema_init), device=self.device)
        self.lr_tensor = torch.tensor(float(lr), device=self.device)
        self.opt = torch.optim.AdamW(self.params, lr=self.lr_tensor, weight_decay=weight_decay, capturable=True, foreach=True)
        self.loss_acc = torch.zeros((), device=self.device)
        self._reset_pred_params()

        self._capture()

    def _reset_pred_params(self):
        with torch.no_grad():
            for i in range(self.H):
                nn.init.kaiming_uniform_(self.pw1[i], a=math.sqrt(5))
                bound = 1.0 / math.sqrt(self.dz)
                nn.init.uniform_(self.pb1[i], -bound, bound)
                nn.init.kaiming_uniform_(self.pw2[i], a=math.sqrt(5))
                bound2 = 1.0 / math.sqrt(self.pw2.shape[1])
                nn.init.uniform_(self.pb2[i], -bound2, bound2)

    def _heads(self, z0):
        # z0: (B, dz) -> out: (H, B, dz)
        z = z0.unsqueeze(0).expand(self.H, -1, -1)
        h = F.silu(torch.baddbmm(self.pb1, z, self.pw1))
        return torch.baddbmm(self.pb2, h, self.pw2)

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

    def body(self):
        self.opt.zero_grad(set_to_none=False)
        idx = torch.randint(self.t_lo, self.t_hi, (self.bs,), device=self.device)
        x0 = self.obs(idx)
        xt_cat = torch.cat([self.obs(idx + h) for h in self.hor_list], dim=0)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z0 = self.enc(x0).float()
            tcat = self.tenc(xt_cat).float().view(self.H, self.bs, self.dz)
            out = self._heads(z0)
            per_h_mse = (out - tcat).pow(2).mean(dim=(1, 2))
            loss = (per_h_mse * self.hor_w_t).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 2.0, foreach=True)
        self.opt.step()
        with torch.no_grad():
            self.loss_acc.add_(loss)
            ed, eo = self.ema_d, self.ema_o
            for pt, pe in zip(self.tp, self.ep):
                pt.mul_(ed).addcmul_(pe, eo)

    def _sched_step(self, s, T):
        lr = self.lr0
        if self.lr_schedule == 'cosine':
            if s < self.warmup:
                lr = self.lr0 * (s / max(1, self.warmup))
            else:
                prog = (s - self.warmup) / max(1, T - self.warmup)
                lr = self.lr0 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        elif self.lr_schedule == 'cosine0':
            if s < self.warmup:
                lr = self.lr0 * (s / max(1, self.warmup))
            else:
                prog = (s - self.warmup) / max(1, T - self.warmup)
                lr = self.lr0 * 0.5 * (1.0 + math.cos(math.pi * prog))
        self.lr_tensor.fill_(lr)
        if self.ema_schedule is not None:
            e0, e1 = self.ema_schedule
            ev = e0 + (e1 - e0) * min(1.0, s / max(1, T))
            self.ema_d.fill_(float(ev))
            self.ema_o.fill_(float(1.0 - ev))

    @torch.no_grad()
    def pred_mse_eval(self, n=1024):
        self.enc.eval()
        pos = torch.linspace(46000, 53000, n, device='cuda').long()
        Z0 = self.enc(self.obs(pos)).float()
        out = self._heads(Z0)
        tgt = self.tenc(torch.cat([self.obs(pos + h) for h in self.hor_list], 0)).float().view(self.H, n, self.dz)
        mse = float(((out - tgt).pow(2).mean(dim=(1, 2)) * self.hor_w_t).sum())
        self.enc.train()
        return round(mse, 6)

    @torch.no_grad()
    def eval(self):
        self.enc.eval()
        w = self.world
        pos = torch.linspace(55000, 62000, 2048, device='cuda').long()
        Z = self.enc(self.obs(pos)).float()
        self.enc.train()
        Zc = Z - Z.mean(0, keepdim=True)
        half = 1024
        A = torch.cat([Zc[:half], torch.ones(half, 1, device='cuda')], 1)
        B = torch.cat([Zc[half:], torch.ones(half, 1, device='cuda')], 1)
        reg = torch.eye(self.dz + 1, device='cuda') * 5.0
        reg[-1, -1] = 0.0
        M_y = w['M'][pos]
        oh = F.one_hot(M_y, 8).float()
        Wm = torch.linalg.solve(A.T @ A + reg, A.T @ (oh[:half] - oh[:half].mean(0)))
        lin_M = float(((B @ Wm).argmax(-1) == M_y[half:]).float().mean())
        km = KMeans(n_clusters=8, n_init=4, random_state=0).fit_predict(Zc.cpu().numpy())
        km_ari = adjusted_rand_score(M_y.cpu().numpy(), km)
        Yd = w['D'][pos]
        yd_m = Yd[:half].mean(0)
        Wd = torch.linalg.solve(A.T @ A + reg, A.T @ (Yd[:half] - yd_m))
        pd = B @ Wd + yd_m
        R2_D = float((1 - (Yd[half:] - pd).pow(2).mean(0) / Yd[half:].var(0).clamp_min(1e-8)).mean())
        return dict(lin_M=round(lin_M, 4), km_ari=round(km_ari, 4), R2_D=round(R2_D, 4))

    def run_job(self, T, seed, milestones=None):
        torch.manual_seed(seed * 1000 + 101)
        for m in self.enc.modules():
            if isinstance(m, (nn.Linear, nn.LayerNorm)):
                m.reset_parameters()
        self.tenc.load_state_dict(self.enc.state_dict())
        torch.manual_seed(seed * 1000 + 202)
        self._reset_pred_params()
        for st in self.opt.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    v.zero_()
        self.loss_acc.zero_()
        e_init = float(self.ema_schedule[0] if self.ema_schedule else self.ema0)
        self.ema_d.fill_(e_init)
        self.ema_o.fill_(1.0 - e_init)
        if milestones is None:
            milestones = sorted(set(max(1, int(T * f)) for f in (0.25, 0.5, 0.75, 1.0)))
        mset = set(milestones)
        trace = {}
        t0 = time.time()
        prev_s = 0
        for s in range(1, T + 1):
            self._sched_step(s, T)
            self.g.replay()
            if s in mset or s == T:
                loss_avg = float(self.loss_acc.item()) / max(1, s - prev_s)
                self.loss_acc.zero_()
                e = self.eval()
                pmse = self.pred_mse_eval()
                trace[str(s)] = dict(lin_M=e['lin_M'], km_ari=e['km_ari'], R2_D=e['R2_D'],
                                     loss_avg=round(loss_avg, 5), pred_mse=pmse)
                prev_s = s
        torch.cuda.synchronize()
        e = self.eval()
        out = dict(e)
        out.update(T=T, seed=seed, sec=round(time.time() - t0, 2),
                   pred_mse=self.pred_mse_eval(), trace=trace)
        return out


def run_and_save(config_name, arch_kw, job_list, worlds_cache):
    """job_list: list of dicts {beta, world_seed, seed, T}. Appends each finished job immediately."""
    rows_new = []
    for jb in job_list:
        key = (jb['beta'], jb['world_seed'])
        if key not in worlds_cache:
            from research.dynamics.mode_gate_phase_transition import build_gate_world
            worlds_cache[key] = build_gate_world('cuda', beta=jb['beta'], seed=jb['world_seed'])
        j = WSJEPA(worlds_cache[key], **arch_kw)
        r = j.run_job(jb['T'], jb['seed'])
        row = dict(config_name=config_name, beta=jb['beta'], world_seed=jb['world_seed'],
                   seed=jb['seed'], T=jb['T'],
                   ctx=arch_kw.get('ctx', 1), lag=arch_kw.get('lag', 8),
                   hor=list(j.hor_list) if len(j.hor_list) > 1 else arch_kw.get('hor', 4),
                   arch=dict(dz=arch_kw.get('dz', 64), hid=arch_kw.get('hid', 256),
                             n_blocks=arch_kw.get('n_blocks', 2), arch=arch_kw.get('arch', 'preln')),
                   ema_schedule=arch_kw.get('ema_schedule', arch_kw.get('ema', 0.99)),
                   lr_schedule=arch_kw.get('lr_schedule', 'const'),
                   lr=arch_kw.get('lr', 1.5e-3), weight_decay=arch_kw.get('weight_decay', 1e-4),
                   hor_weights=arch_kw.get('hor_weights', None),
                   **r)
        del j
        torch.cuda.empty_cache()
        rows_new.append(row)
        append_results([row])
        print(f"[{config_name}] beta={jb['beta']} ws={jb['world_seed']} seed={jb['seed']} T={jb['T']} -> "
              f"linM={row['lin_M']} ARI={row['km_ari']} R2D={row['R2_D']} ({row['sec']}s)", flush=True)
    return rows_new


def append_results(rows):
    existing = json.loads(OUT_PATH.read_text(encoding='utf-8')) if OUT_PATH.exists() else []
    existing.extend(rows)
    tmp = OUT_PATH.with_suffix('.tmp')
    tmp.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(OUT_PATH)
