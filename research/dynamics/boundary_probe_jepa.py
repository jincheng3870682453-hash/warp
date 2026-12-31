"""Boundary-probe JEPA: hunt for NEW emergent mechanisms by pushing minimal JEPA
into extreme physical regimes (no labels, no Pauli repulsion, no contrastive pairs,
no hand-tuned variance weights in the loss).

Five boundary families (each is ONE minimal physical assumption):
  A. Conservative / orthogonal dynamics: predictor = pure orthogonal map (Newton-Schulz
     orthogonalization of W -> norm/volume preserving linear flow, Liouville-like).
  B. True stop-gradient self-target (no EMA inertia at all; target = current enc(x_{t+K})
     detached). Distinct from stage-1 'ema=0' which actually froze random init weights!
  C. Frozen random target encoder (fixed random coordinate system, zero target learning).
  D. Low-rank linear predictor bottleneck (rank r in {2,4,8,16}) -> Koopman-like pressure
     on nonlinear encoder to find coordinates where dynamics are simple linear flows.
  E. Direction-blind JEPA: half of each batch predicts t+K from t, half predicts t-K from t,
     with NO direction flag given to predictor. Plus multi-scale random horizon probe.

Post-hoc X-ray ONLY (never used in loss):
  R2_S  : out-of-sample linear R2 of continuous hidden skeleton S
  lin_M : out-of-sample linear accuracy on 8 hidden discrete modes (chance = 0.125)
  R2_D  : out-of-sample linear R2 of loud decoy order D
  N_leak: out-of-sample linear R2 decoding PURE fresh random observation noise (8-dim
          projection of eps_t) -> did the model spontaneously ignore pure noise?
  erank : effective rank of Z
  z_std : mean per-dim std of Z
We also record an UNTRAINED frozen random encoder's metrics as reference baseline.
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.dynamics.first_principles_jepa import build_world

OUT_DIR = Path(__file__).resolve().parents[2] / 'results' / 'first_principles'
OUT_JSON = OUT_DIR / 'fp_boundary_probes.json'


class EncMLP(nn.Module):
    def __init__(self, x_dim=128, dz=32, hid=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(x_dim, hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.SiLU(),
            nn.Linear(hid, dz),
        )

    def forward(self, x):
        return self.net(x)


class PredMLP(nn.Module):
    def __init__(self, dz=32, hid=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dz, hid), nn.SiLU(),
            nn.Linear(hid, dz),
        )

    def forward(self, z):
        return self.net(z)


def orth_from_w(W, iters=5):
    # Newton-Schulz polar factor: pure matmuls, CUDA-Graph safe (no cusolver QR).
    n = W.shape[0]
    X = W / (W.norm() * math.sqrt(n) + 1e-6) * 2.0
    for _ in range(iters):
        X = 1.5 * X - 0.5 * (X @ X.T) @ X
    return X


class BoundaryGroup:
    """One shared model + optimizer + CUDA Graph per (pred_kind, target_mode, loss_kind, r)."""

    def __init__(self, world, pred_kind='mlp', target_mode='ema', loss_kind='mse', r=16,
                 batch_size=128, lr=1.5e-3, device='cuda'):
        self.device = torch.device(device)
        self.world = world
        self.pred_kind = pred_kind
        self.target_mode = target_mode
        self.loss_kind = loss_kind
        self.r = r
        self.bs = batch_size
        self.dz = 32
        torch.manual_seed(777)

        self.enc = EncMLP(128, 32).to(self.device)
        self.tenc = EncMLP(128, 32).to(self.device)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        self.pred_mlp = PredMLP(32).to(self.device)
        self.pred_lin = nn.Linear(32, 32, bias=False).to(self.device)
        self.U = nn.Parameter(torch.randn(32, 16, device=self.device) * 0.25)
        self.V = nn.Parameter(torch.randn(16, 32, device=self.device) * 0.25)

        params = [p for m in (self.enc, self.pred_mlp, self.pred_lin) for p in m.parameters()] + [self.U, self.V]
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4, capturable=True, foreach=True)

        self.hor_buf = torch.ones((), dtype=torch.long, device=self.device)
        self.ema_d = torch.full((), 0.99, device=self.device)
        self.dir_sign = torch.ones(batch_size, device=self.device)
        self.arange_bs = torch.arange(batch_size, device=self.device)
        self.perm_idx = torch.randperm(41000, device=self.device) + 2000
        # frozen random tenc initial copy saved for reset
        self.init_enc_sd = {k: v.detach().clone() for k, v in self.enc.state_dict().items()}

        self._capture()

    def pred_fn(self, z):
        if self.pred_kind == 'mlp':
            return self.pred_mlp(z)
        if self.pred_kind == 'orth':
            return z @ orth_from_w(self.pred_lin.weight).T
        if self.pred_kind == 'lr':
            Wlr = self.U[:, :self.r] @ self.V[:self.r, :]
            return z @ Wlr.T
        raise ValueError(self.pred_kind)

    def body_graph(self):
        # identical to body but EMA update fully tensor-driven for CUDA Graph
        w = self.world
        self.opt.zero_grad(set_to_none=False)
        raw_pos = (self.step_buf * self.bs + self.arange_bs) % 40000
        idx = self.perm_idx[raw_pos]
        x0 = w['base_x'][idx] + w['eps'][idx] + w['spikes'][idx]
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z = self.enc(x0)
        tpos = idx + (self.dir_sign * self.hor_buf.float()).long()
        xt = w['base_x'][tpos] + w['eps'][tpos] + w['spikes'][tpos]
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            if self.target_mode == 'sg':
                tgt = self.enc(xt)
            else:
                tgt = self.tenc(xt)
            out = self.pred_fn(z)
        tf = tgt.float().detach()
        of = out.float()
        if self.loss_kind == 'cos':
            loss = (1.0 - F.cosine_similarity(of, tf, dim=-1)).mean()
        else:
            loss = F.mse_loss(of, tf)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.opt.param_groups[0]['params']], 2.0, foreach=True)
        self.opt.step()

        if self.target_mode == 'ema':
            with torch.no_grad():
                one_minus = self.ema_one_minus
                for pt, pe in zip(self.tenc.parameters(), self.enc.parameters()):
                    pt.mul_(self.ema_d).addcmul_(pe, one_minus, value=1.0)
        return loss

    def _capture(self):
        self.step_buf = torch.zeros((), dtype=torch.long, device=self.device)
        self.ema_one_minus = torch.full((), 0.01, device=self.device)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(5):
                self.body_graph()
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            self.body_graph()
        torch.cuda.synchronize()

    @torch.no_grad()
    def reset_state(self, seed, hor=1, ema=0.99, dir_blind=False, frozen_seed=999):
        torch.manual_seed(seed)
        enc_new = EncMLP(128, 32).to(self.device)
        self.enc.load_state_dict(enc_new.state_dict())
        if self.target_mode == 'fro':
            torch.manual_seed(frozen_seed)
            t_new = EncMLP(128, 32).to(self.device)
            self.tenc.load_state_dict(t_new.state_dict())
        else:
            self.tenc.load_state_dict(self.enc.state_dict())
        for m in (self.pred_mlp, self.pred_lin):
            torch.manual_seed(seed + 500)
            for mm in m.modules():
                if isinstance(mm, nn.Linear):
                    mm.reset_parameters()
        # randomize U, V deterministically per seed
        g_cpu = torch.Generator().manual_seed(seed + 77)
        with torch.no_grad():
            self.U.copy_(torch.randn(32, 16, generator=g_cpu).to(self.device) * 0.25)
            self.V.copy_(torch.randn(16, 32, generator=g_cpu).to(self.device) * 0.25)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        # reset AdamW state in place (keep tensor addresses for captured graph)
        for st in self.opt.state.values():
            for k, v in st.items():
                if k == 'step':
                    v.zero_()
                elif torch.is_tensor(v):
                    v.zero_()
        self.hor_buf.fill_(hor)
        self.ema_d.fill_(ema)
        self.ema_one_minus.fill_(1.0 - ema)
        if dir_blind:
            g_dir = torch.Generator(device=self.device).manual_seed(seed + 31)
            signs = torch.where(torch.rand(self.bs, generator=g_dir, device=self.device) > 0.5,
                                torch.tensor(1.0, device=self.device),
                                torch.tensor(-1.0, device=self.device))
            self.dir_sign.copy_(signs)
        else:
            self.dir_sign.fill_(1.0)

    def run_job(self, cfg, steps, seed):
        t0 = time.time()
        self.reset_state(seed=seed * 1000 + 17, hor=cfg['hor'], ema=cfg['ema'],
                         dir_blind=cfg['dir_blind'], frozen_seed=4242)
        self.enc.train()
        rng = np.random.default_rng(seed * 999 + 5)
        for step in range(steps):
            if cfg['multih']:
                k = int(rng.choice([1, 4, 16, 64]))
                self.hor_buf.fill_(k)
            self.step_buf.fill_(step)
            self.g.replay()
        torch.cuda.synchronize()
        res = self.xray_eval(self.world, self.enc)
        res.update(dict(name=cfg['name'], seed=seed, sec=round(time.time() - t0, 2)))
        return res

    @torch.no_grad()
    def xray_eval(self, world, enc):
        return xray_eval_fn(enc, world)


@torch.no_grad()
def xray_eval_fn(enc, world):
    enc.eval()
    dev = world['base_x'].device
    N = 4096
    pos = torch.linspace(55000, 62000, N, device=dev).long()
    x_ev = world['base_x'][pos] + 1.0 * world['eps'][pos] + world['spikes'][pos]
    Z = enc(x_ev).float()
    Zc = Z - Z.mean(0, keepdim=True)

    # fixed orthonormal projection of pure fresh Gaussian noise eps -> 8 dims
    g = torch.Generator().manual_seed(12345)
    Qn, _ = torch.linalg.qr(torch.randn(128, 8, generator=g).to(dev))
    Yn = world['eps'][pos] @ Qn  # pure noise coordinates (std ~ 1)

    half = N // 2
    A_tr = torch.cat([Zc[:half], torch.ones(half, 1, device=dev)], dim=1)
    A_te = torch.cat([Zc[half:], torch.ones(N - half, 1, device=dev)], dim=1)
    reg = 5.0 * torch.eye(A_tr.shape[1], device=dev)
    reg[-1, -1] = 0.0

    def out_r2(Y):
        Yc = Y - Y[:half].mean(0, keepdim=True)
        Wm = torch.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ Yc[:half])
        pred = A_te @ Wm
        ss_res = (Yc[half:] - pred).pow(2).sum(0)
        ss_tot = Yc[half:].pow(2).sum(0).clamp_min(1e-6)
        return (1.0 - ss_res / ss_tot).clamp(-1.0, 1.0)

    S_y = world['S'][pos]
    r2_S = float(out_r2(S_y).mean())
    r2_D = float(out_r2(world['D'][pos]).mean())
    r2_noise = float(out_r2(Yn).mean())

    oh_M = F.one_hot(world['M'][pos], 8).float()
    Wm = torch.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ oh_M[:half])
    lin_M = float(((A_te @ Wm).argmax(-1) == world['M'][pos][half:]).float().mean())

    sv = torch.linalg.svdvals(Zc)
    p = sv / sv.sum().clamp_min(1e-8)
    erank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))
    z_std = float(Z.std(0).mean())
    return dict(R2_S=round(r2_S, 4), lin_M=round(lin_M, 4), R2_D=round(r2_D, 4),
                N_leak=round(r2_noise, 4), erank=round(erank, 2), z_std=round(z_std, 4))


def make_configs():
    cfgs = []

    def add(name, family, pred_kind='mlp', target_mode='ema', loss_kind='mse', r=16,
            hor=8, ema=0.99, dir_blind=False, multih=False):
        cfgs.append(dict(name=name, family=family, pred_kind=pred_kind, target_mode=target_mode,
                         loss_kind=loss_kind, r=r, hor=hor, ema=ema,
                         dir_blind=dir_blind, multih=multih))

    # A. Conservative orthogonal dynamics (norm-preserving linear predictor)
    add('A1_orth_sg_k1', 'A_orth', 'orth', 'sg', 'mse', hor=1)
    add('A2_orth_sg_k8', 'A_orth', 'orth', 'sg', 'mse', hor=8)
    add('A3_orth_ema_k8', 'A_orth', 'orth', 'ema', 'mse', hor=8, ema=0.99)
    add('A4_orth_ema_k32', 'A_orth', 'orth', 'ema', 'mse', hor=32, ema=0.99)
    add('A5_orth_fro_k8', 'A_orth', 'orth', 'fro', 'mse', hor=8)
    add('A6_orth_sg_k8_cos', 'A_orth', 'orth', 'sg', 'cos', hor=8)

    # B. TRUE stop-gradient self-target (no EMA inertia; target is current encoder detached)
    add('B1_sg_mse_k1', 'B_stopgrad', 'mlp', 'sg', 'mse', hor=1)
    add('B2_sg_mse_k8', 'B_stopgrad', 'mlp', 'sg', 'mse', hor=8)
    add('B3_sg_mse_k32', 'B_stopgrad', 'mlp', 'sg', 'mse', hor=32)
    add('B4_sg_cos_k8', 'B_stopgrad', 'mlp', 'sg', 'cos', hor=8)

    # C. Frozen random target coordinate system (zero EMA, target never moves)
    add('C1_fro_mse_k1', 'C_frozen', 'mlp', 'fro', 'mse', hor=1)
    add('C2_fro_mse_k8', 'C_frozen', 'mlp', 'fro', 'mse', hor=8)
    add('C3_fro_mse_k32', 'C_frozen', 'mlp', 'fro', 'mse', hor=32)
    add('C4_fro_cos_k8', 'C_frozen', 'mlp', 'fro', 'cos', hor=8)

    # D. Low-rank linear predictor bottleneck (Koopman linearization pressure)
    for r in (2, 4, 8, 16):
        add(f'D1_lr{r}_k4', 'D_lowrank', 'lr', 'ema', 'mse', r=r, hor=4, ema=0.99)
    add('D5_lr8_k32', 'D_lowrank', 'lr', 'ema', 'mse', r=8, hor=32, ema=0.99)
    add('D6_lr16_k32', 'D_lowrank', 'lr', 'ema', 'mse', r=16, hor=32, ema=0.99)
    add('D7_lr8_sg_k8', 'D_lowrank', 'lr', 'sg', 'mse', r=8, hor=8)

    # E. Direction-blind time arrow & random multi-scale horizon
    add('E1_dirblind_ema_k4', 'E_arrow_ms', 'mlp', 'ema', 'mse', hor=4, ema=0.99, dir_blind=True)
    add('E2_dirblind_ema_k16', 'E_arrow_ms', 'mlp', 'ema', 'mse', hor=16, ema=0.99, dir_blind=True)
    add('E3_dirblind_fro_k8', 'E_arrow_ms', 'mlp', 'fro', 'mse', hor=8, dir_blind=True)
    add('E4_ms_ema', 'E_arrow_ms', 'mlp', 'ema', 'mse', multih=True, ema=0.99)
    add('E5_ms_ema095', 'E_arrow_ms', 'mlp', 'ema', 'mse', multih=True, ema=0.95)
    add('E6_ms_sg', 'E_arrow_ms', 'mlp', 'sg', 'mse', multih=True)
    add('E7_ms_fro', 'E_arrow_ms', 'mlp', 'fro', 'mse', multih=True)

    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    world = build_world('cuda')

    # Untrained frozen random encoder reference baseline
    torch.manual_seed(2026)
    ref_enc = EncMLP(128, 32).cuda()
    ref = xray_eval_fn(ref_enc, world)
    print('Frozen untrained random encoder reference:', ref, flush=True)

    cfgs = make_configs()
    if args.smoke:
        cfgs = cfgs[:6] + [c for c in cfgs if c['name'] in ('D1_lr2_k4', 'E1_dirblind_ema_k4', 'E4_ms_ema', 'B1_sg_mse_k1')]
        steps, seeds = 300, 1
    else:
        steps, seeds = args.steps, args.seeds

    # group configs by graph structure so each graph is captured once
    groups = {}
    for c in cfgs:
        key = (c['pred_kind'], c['target_mode'], c['loss_kind'], c['r'])
        groups.setdefault(key, []).append(c)
    print(f'{len(cfgs)} configs in {len(groups)} graph groups, steps={steps}, seeds={seeds}', flush=True)

    rows = []
    if OUT_JSON.exists() and not args.smoke:
        rows = json.loads(OUT_JSON.read_text(encoding='utf-8'))
    done = {(r['name'], r['seed']) for r in rows}

    for key, gc in groups.items():
        t0 = time.time()
        grp = BoundaryGroup(world, pred_kind=gc[0]['pred_kind'], target_mode=gc[0]['target_mode'],
                            loss_kind=gc[0]['loss_kind'], r=gc[0]['r'])
        print(f'captured group {key} in {time.time() - t0:.2f}s', flush=True)
        for c in gc:
            for s in range(seeds):
                if (c['name'], s) in done and not args.smoke:
                    continue
                r = grp.run_job(c, steps=steps, seed=s)
                if not args.smoke:
                    rows.append(r)
                    tmp = OUT_JSON.with_suffix('.tmp')
                    tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
                    tmp.replace(OUT_JSON)
                print(f"{c['name']:22s} s{s} ({r['sec']}s) R2_S={r['R2_S']:.3f} "
                      f"linM={r['lin_M']:.3f} R2_D={r['R2_D']:.3f} N_leak={r['N_leak']:.3f} "
                      f"erank={r['erank']} z_std={r['z_std']}", flush=True)


if __name__ == '__main__':
    main()
