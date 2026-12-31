# -*- coding: utf-8 -*-
"""
ws_lab: Weak-signal JEPA architecture/engineering lab.
Constraints:
  - Decoy 100% ON, raw obs untouched: x = base_x + eps + spikes.
  - Loss is PURE MSE only (single or multi horizon). No label use in training.
  - Train sampling strictly outside test positions [55000, 62000].
  - Fully GPU-resident schedules inside CUDA graph (no per-step CPU-GPU sync).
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

OUT_PATH = Path(__file__).resolve().parents[2] / 'results/first_principles/ws_results.json'


class PreLNBlock(nn.Module):
    def __init__(self, hid):
        super().__init__()
        self.l = nn.Linear(hid, hid)
        self.n = nn.LayerNorm(hid)

    def forward(self, h):
        return h + F.silu(self.l(self.n(h)))


class WSEnc(nn.Module):
    """Pre-LN residual encoder on concatenated multi-frame context (or dual branch)."""
    def __init__(self, in_dim=128, dz=64, hid=256, n_blocks=2, arch='preln', ctx=1):
        super().__init__()
        self.arch = arch
        self.ctx = ctx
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


def make_obs_fn(world, ctx=1, lag=8):
    offsets = [-i * lag for i in range(ctx)]
    b, e, s = world['base_x'], world['eps'], world['spikes']

    def obs(idx):
        return torch.cat([b[idx + o] + e[idx + o] + s[idx + o] for o in offsets], dim=-1)
    return obs


class WSJEPA:
    def __init__(self, world, dz=64, hid=256, n_blocks=2, arch='preln',
                 ctx=1, lag=8, hor=4, multi_hor=None, hor_weights=None,
                 lr=1.5e-3, weight_decay=1e-4, bs=128,
                 ema=0.99, ema_schedule=None, lr_schedule='const', warmup=300,
                 t_lo=2000, t_hi=44000, pred_hid=256, max_T=64000):
        self.world = world
        self.device = torch.device('cuda')
        self.dz = dz
        self.ctx = ctx
        self.lag = lag
        self.bs = bs
        self.hor_list = tuple(multi_hor) if multi_hor is not None else (hor,)
        self.H = len(self.hor_list)
        self.hor_weights = list(hor_weights) if hor_weights is not None else [1.0 / self.H] * self.H
        self.wsum = sum(self.hor_weights)
        self.lr0 = lr
        self.wd = weight_decay
        self.ema0 = ema
        self.ema_schedule = ema_schedule
        self.lr_schedule = lr_schedule
        self.warmup = warmup
        self.t_lo, self.t_hi = t_lo, t_hi
        self.max_T = max_T

        self.obs = make_obs_fn(world, ctx, lag)
        self.in_dim = 128 * ctx
        torch.manual_seed(777)
        self.enc = WSEnc(self.in_dim, dz, hid, n_blocks, arch, ctx).to(self.device)
        self.tenc = copy.deepcopy(self.enc)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        self.pred = nn.Sequential(nn.Linear(dz, pred_hid), nn.SiLU(), nn.Linear(pred_hid, dz * self.H)).to(self.device)
        self.params = list(self.enc.parameters()) + list(self.pred.parameters())
        self.ms = [torch.zeros_like(p) for p in self.params]
        self.vs = [torch.zeros_like(p) for p in self.params]

        self.lr_val = torch.tensor(float(lr), device=self.device)
        self.ema_val = torch.tensor(float(ema if ema_schedule is None else ema_schedule[0]), device=self.device)
        self.bc1_val = torch.tensor(1.0, device=self.device)
        self.bc2_val = torch.tensor(1.0, device=self.device)
        self.wd_mul = torch.tensor(1.0 - lr * weight_decay, device=self.device)
        self.loss_acc = torch.zeros((), device=self.device)

        self._capture()

    def _build_tables(self):
        T = self.max_T
        s = torch.arange(1, T + 1, dtype=torch.float64)
        lr = torch.full_like(s, self.lr0)
        if self.lr_schedule == 'cosine':
            # warmup then cosine decay to 10% lr
            warm = torch.clamp(s / max(1, self.warmup), max=1.0)
            prog = torch.clamp((s - self.warmup) / max(1, T - self.warmup), 0.0, 1.0)
            # note: prog computed against full max_T for const, recomputed per-run in set_T if needed
        self.register_buffer_dummy = None
        # Build on numpy for exact control per run (tables rebuilt in run_job for exact T)
        self.lr_table = torch.full((T + 1,), self.lr0, device=self.device)
        self.ema_table = torch.full((T + 1,), float(self.ema0 if self.ema_schedule is None else self.ema_schedule[0]), device=self.device)
        self.bc1_table = torch.ones((T + 1,), device=self.device)
        self.bc2_table = torch.ones((T + 1,), device=self.device)
        self.wd_table = torch.full((T + 1,), 1.0 - self.lr0 * self.wd, device=self.device)

    def _fill_tables(self, T):
        s = np.arange(T + 1, dtype=np.float64)
        s[0] = 1.0
        lr = np.full(T + 1, self.lr0, dtype=np.float64)
        if self.lr_schedule == 'cosine':
            warm = np.minimum(1.0, s / max(1, self.warmup))
            prog = np.clip((s - self.warmup) / max(1, T - self.warmup), 0.0, 1.0)
            lr = self.lr0 * np.where(s < self.warmup, warm, 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * prog)))
        elif self.lr_schedule == 'cosine0':
            warm = np.minimum(1.0, s / max(1, self.warmup))
            prog = np.clip((s - self.warmup) / max(1, T - self.warmup), 0.0, 1.0)
            lr = self.lr0 * np.where(s < self.warmup, warm, 0.5 * (1.0 + np.cos(np.pi * prog)))
        if self.ema_schedule is None:
            ema = np.full(T + 1, float(self.ema0), dtype=np.float64)
        else:
            e0, e1 = self.ema_schedule
            ema = e0 + (e1 - e0) * np.clip(s / max(1, T), 0.0, 1.0)
        bc1 = 1.0 / (1.0 - 0.9 ** s)
        bc2 = 1.0 / np.sqrt(1.0 - 0.999 ** s)
        wd = 1.0 - lr * self.wd
        self.lr_table[:T + 1].copy_(torch.from_numpy(lr).float().to(self.device))
        self.ema_table[:T + 1].copy_(torch.from_numpy(ema).float().to(self.device))
        self.bc1_table[:T + 1].copy_(torch.from_numpy(bc1).float().to(self.device))
        self.bc2_table[:T + 1].copy_(torch.from_numpy(bc2).float().to(self.device))
        self.wd_table[:T + 1].copy_(torch.from_numpy(wd).float().to(self.device))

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
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()
        idx = torch.randint(self.t_lo, self.t_hi, (self.bs,), device=self.device)
        x0 = self.obs(idx)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z0 = self.enc(x0).float()
            preds = self.pred(z0).view(self.bs, self.H, self.dz)
            loss = torch.zeros((), device=self.device)
            for i, (h, hw) in enumerate(zip(self.hor_list, self.hor_weights)):
                tgt = self.tenc(self.obs(idx + h)).float()
                loss = loss + (hw / self.wsum) * F.mse_loss(preds[:, i], tgt)
        loss.backward()
        with torch.no_grad():
            self.loss_acc.add_(loss)
            lr = self.lr_val
            ed = self.ema_val
            bc1 = self.bc1_val
            bc2 = self.bc2_val
            grads = [p.grad for p in self.params]
            gnorm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
            clip = torch.clamp(2.0 / (gnorm + 1e-6), max=1.0)
            grads = [g * clip for g in grads]
            torch._foreach_mul_(self.ms, 0.9)
            torch._foreach_add_(self.ms, grads, alpha=0.1)
            torch._foreach_mul_(self.vs, 0.999)
            torch._foreach_addcmul_(self.vs, grads, grads, value=0.001)
            lr_bc1 = lr * bc1
            wdm = self.wd_mul
            for p, m, v in zip(self.params, self.ms, self.vs):
                denom = v.sqrt() * bc2 + 1e-8
                u = torch.div(m * lr_bc1, denom)
                p.mul_(wdm).sub_(u)
            for pt, pe in zip(self.tenc.parameters(), self.enc.parameters()):
                pt.lerp_(pe, 1.0 - ed)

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
        self.lr_val.fill_(lr)
        self.wd_mul.fill_(1.0 - lr * self.wd)
        self.bc1_val.fill_(1.0 / (1.0 - 0.9 ** s))
        self.bc2_val.fill_(1.0 / math.sqrt(1.0 - 0.999 ** s))
        if self.ema_schedule is not None:
            e0, e1 = self.ema_schedule
            self.ema_val.fill_(float(e0 + (e1 - e0) * min(1.0, s / max(1, T))))
        else:
            self.ema_val.fill_(float(self.ema0))

    @torch.no_grad()
    def pred_mse_eval(self, n=1024):
        self.enc.eval()
        pos = torch.linspace(46000, 53000, n, device='cuda').long()
        Z0 = self.enc(self.obs(pos)).float()
        errs = []
        for i, h in enumerate(self.hor_list):
            tgt = self.tenc(self.obs(pos + h)).float()
            pr = self.pred(Z0).view(-1, self.H, self.dz)[:, i]
            errs.append(float(F.mse_loss(pr, tgt)))
        self.enc.train()
        return round(float(np.mean(errs)), 6)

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
        for m in self.pred.modules():
            if isinstance(m, nn.Linear):
                m.reset_parameters()
        for m in self.ms + self.vs:
            m.zero_()
        self.loss_acc.zero_()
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


def append_results(rows):
    existing = json.loads(OUT_PATH.read_text(encoding='utf-8')) if OUT_PATH.exists() else []
    existing.extend(rows)
    tmp = OUT_PATH.with_suffix('.tmp')
    tmp.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(OUT_PATH)
