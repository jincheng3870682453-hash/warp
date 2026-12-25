"""Clean action-conditioned JEPA boundary world: forced coupled pendulums with RK4 substeps.

Fixes vs v1: actions apply FORCE (torque on angular acceleration), NOT position teleports;
no position hard-clipping (circle coordinates sin/cos are naturally bounded);
10 RK4 substeps per frame -> numerically exact and smooth; actions held for sustained durations.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import os
_REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(os.environ.get('JEPA_RESULTS_DIR', str(_REPO_ROOT / 'results' / 'first_principles')))
OUT_JSON = OUT_DIR / 'fp_action_physics_v2.json'


def build_pendulum_world(device='cuda', n_frames=80000, seed=909, act_period=12, act_scale=1.4, n_modes=8):
    cache_dir = Path(os.environ.get('JEPA_CACHE_DIR', str(_REPO_ROOT / '.cache')))
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f'pendulum_world_{seed}_{act_period}_{act_scale}_{n_frames}.pt'
    if cache_path.exists():
        dev = torch.device(device)
        w = torch.load(cache_path, map_location=dev, weights_only=False)
        w['g0'] = w['g0'].to(dev)
        w['mode_bias'] = w['mode_bias'].to(dev)
        return w
    rng = np.random.default_rng(seed)
    dt = 1.0
    n_sub = 10
    h = dt / n_sub

    # transition matrix with preferred pairs (structured Markov chain, not iid)
    Tmat = np.full((n_modes, n_modes), 0.012 / (n_modes - 1))
    Tmat[0, 1] = Tmat[2, 3] = Tmat[4, 5] = 0.006
    Tmat[1, 2] = Tmat[5, 6] = 0.006
    for k in range(n_modes):
        Tmat[k, k] = 1.0 - Tmat[k].sum()
    mode_bias = np.linspace(-0.42, 0.42, n_modes) + rng.normal(0, 0.03, n_modes)

    # angles x (3,) and angular velocities v (3,)
    x = rng.uniform(-math.pi, math.pi, 3).astype(np.float64)
    v = rng.normal(0, 0.4, 3).astype(np.float64)
    g0 = np.array([1.0, 0.72, 0.50], dtype=np.float64)  # natural frequencies squared scale
    gamma = 0.06
    cpl = 0.55

    M_arr = np.zeros(n_frames, dtype=np.int64)
    A_arr = np.zeros((n_frames, 4), dtype=np.float64)  # torque on pendulum 0 (a0,a1 sum?) keep 4 controls: a0->P0, a1->P1, a2->P0-P1, a3->P2 weak
    X_arr = np.zeros((n_frames, 3), dtype=np.float64)
    V_arr = np.zeros((n_frames, 3), dtype=np.float64)

    # Generate smooth piecewise-constant control torques (held for ~act_period frames)
    raw_acts = rng.normal(0, act_scale, (n_frames // max(1, act_period // 2) + 10, 4))
    # stretch by interpolation to frames -> smooth piecewise-constant-ish forces
    t_ctrl = np.arange(len(raw_acts)) * (act_period / 2)
    t_all = np.arange(n_frames)
    for c in range(4):
        A_arr[:, c] = np.interp(t_all, t_ctrl, raw_acts[:, c])

    m = 3

    def accel(xx, vv, mm, aa):
        om2 = g0 * (1.0 + mode_bias[mm])
        a0 = -om2 * np.sin(xx) - gamma * vv
        # ring coupling sin(x_{j+1} - x_j)
        for j in range(3):
            jp = (j + 1) % 3
            jm = (j - 1) % 3
            a0[j] += cpl * (np.sin(xx[jp] - xx[j]) + np.sin(xx[jm] - xx[j]))
        # external torques: P0 gets a0 + 0.5*a2; P1 gets a1 - 0.5*a2; P2 gets 0.4*a3
        a0[0] += aa[0] + 0.5 * aa[2]
        a0[1] += aa[1] - 0.5 * aa[2]
        a0[2] += 0.4 * aa[3]
        return a0

    for t in range(n_frames):
        M_arr[t] = m
        X_arr[t] = x
        V_arr[t] = v
        aa = A_arr[t]
        # RK4 integration of (x, v)
        for _ in range(n_sub):
            k1x = v; k1v = accel(x, v, m, aa)
            k2x = v + 0.5 * h * k1v; k2v = accel(x + 0.5 * h * k1x, v + 0.5 * h * k1v, m, aa)
            k3x = v + 0.5 * h * k2v; k3v = accel(x + 0.5 * h * k2x, v + 0.5 * h * k2v, m, aa)
            k4x = v + h * k3v; k4v = accel(x + h * k3x, v + h * k3v, m, aa)
            x = x + (h / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
            v = v + (h / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        # small process noise on velocity only
        v = v + rng.normal(0, 0.015, 3)
        # Markov switch
        if rng.random() < (1.0 - Tmat[m, m]):
            probs = Tmat[m].copy(); probs[m] = 0.0; probs /= probs.sum()
            m = int(rng.choice(n_modes, p=probs))

    # Ground-truth latent state S: circle coordinates of positions + velocities scaled
    S = np.concatenate([np.sin(X_arr), np.cos(X_arr), V_arr * 0.5], axis=1).astype(np.float32)  # 9D clean truth

    # Loud smooth decoy (independent Stuart-Landau via substeps, NEVER clipped at +-3)
    D = np.zeros((n_frames, 4), dtype=np.float64)
    pd_ = np.array([1.0, 0.2, 0.5, 1.2], dtype=np.float64)
    wd = np.array([0.55, 0.27])
    for t in range(n_frames):
        D[t] = pd_
        for _ in range(5):
            for j in range(2):
                xx, yy = pd_[2 * j], pd_[2 * j + 1]
                r2 = xx * xx + yy * yy
                pd_[2 * j] = xx + (0.2 * ((1.0 - r2) * xx - wd[j] * yy) + rng.normal(0, 0.004))
                pd_[2 * j + 1] = yy + (0.2 * (wd[j] * xx + (1.0 - r2) * yy) + rng.normal(0, 0.004))

    oh = np.eye(n_modes)[M_arr]
    # Observable signal features: positions, velocities, and nonlinear interactions of mode with state
    h_vec = np.concatenate([np.sin(X_arr), np.cos(X_arr), V_arr, oh * 0.8], axis=1)  # 3+3+3+8 = 17 dims
    U = np.tanh(h_vec @ rng.normal(0, 1.0 / math.sqrt(17), (17, 64)) + rng.normal(0, 0.4, 64))
    U = U @ rng.normal(0, 1.0 / math.sqrt(64), (64, 64))
    U = (U - U.mean(0)) / (U.std(0) + 1e-6)

    Dfeat = np.tanh(D @ rng.normal(0, 1.5, (4, 64)) + rng.normal(0, 0.3, 64))
    Dfeat = Dfeat @ rng.normal(0, 1.0 / math.sqrt(64), (64, 64))
    Dfeat = (Dfeat - Dfeat.mean(0)) / (Dfeat.std(0) + 1e-6) * 6.0  # 36x variance decoy

    Q_obs = np.linalg.qr(rng.normal(0, 1, (128, 128)))[0]
    base_x = np.concatenate([U, Dfeat], axis=1) @ Q_obs
    eps = rng.normal(0, 1.0, (n_frames, 128)).astype(np.float32)
    spike_mask = (rng.random(n_frames) < 0.02).astype(np.float32)[:, None]
    spikes = (spike_mask * rng.standard_t(df=2.0, size=(n_frames, 128))).astype(np.float32)

    dev = torch.device(device)
    world = dict(
        base_x=torch.from_numpy(base_x).float().to(dev),
        eps=torch.from_numpy(eps).float().to(dev),
        spikes=torch.from_numpy(spikes).float().to(dev),
        S=torch.from_numpy(S).float().to(dev),  # 9D truth (6 circle + 3 vel)
        X=torch.from_numpy(X_arr).float().to(dev),
        V=torch.from_numpy(V_arr).float().to(dev),
        M=torch.from_numpy(M_arr).long().to(dev),
        D=torch.from_numpy(D).float().to(dev),
        A=torch.from_numpy(A_arr).float().to(dev),
        g0=torch.tensor(g0, device=dev, dtype=torch.float64),
        mode_bias=torch.tensor(mode_bias, device=dev, dtype=torch.float64),
        gamma=gamma, cpl=cpl,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(world, cache_path)
    return world


def physics_rollout(w, x0, v0, m0, a_seq):
    """Exact deterministic RK4 counterfactual rollout from initial (x0,v0,m0) with torque seq a_seq (N,K,4)."""
    N, K, _ = a_seq.shape
    dev = x0.device
    h = 0.1
    g0 = w['g0'].to(torch.float64)
    mb = w['mode_bias']
    gamma, cpl = w['gamma'], w['cpl']
    x = x0.clone().double()
    v = v0.clone().double()
    m = m0.clone()

    def accel(xx, vv, aa):
        om2 = g0[None, :] * (1.0 + mb[m])[:, None]
        acc = -om2 * torch.sin(xx) - gamma * vv
        for j in range(3):
            jp, jm = (j + 1) % 3, (j - 1) % 3
            acc[:, j] += cpl * (torch.sin(xx[:, jp] - xx[:, j]) + torch.sin(xx[:, jm] - xx[:, j]))
        acc[:, 0] += aa[:, 0] + 0.5 * aa[:, 2]
        acc[:, 1] += aa[:, 1] - 0.5 * aa[:, 2]
        acc[:, 2] += 0.4 * aa[:, 3]
        return acc

    for k in range(K):
        aa = a_seq[:, k].double()
        for _ in range(10):
            k1x = v; k1v = accel(x, v, aa)
            k2x = v + 0.5 * h * k1v; k2v = accel(x + 0.5 * h * k1x, v + 0.5 * h * k1v, aa)
            k3x = v + 0.5 * h * k2v; k3v = accel(x + 0.5 * h * k2x, v + 0.5 * h * k2v, aa)
            k4x = v + h * k3v; k4v = accel(x + h * k3x, v + h * k3v, aa)
            x = x + (h / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
            v = v + (h / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
    return torch.cat([torch.sin(x), torch.cos(x), v * 0.5], dim=-1).float()


class EncMLP(nn.Module):
    def __init__(self, x_dim=128, dz=32, hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(x_dim, hid), nn.SiLU(),
                                 nn.Linear(hid, hid), nn.SiLU(),
                                 nn.Linear(hid, dz))

    def forward(self, x):
        return self.net(x)


class ActionPred(nn.Module):
    def __init__(self, dz=32, a_dim=64, hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dz + a_dim, hid), nn.SiLU(),
                                 nn.Linear(hid, hid), nn.SiLU(),
                                 nn.Linear(hid, dz))

    def forward(self, z, a_flat):
        return self.net(torch.cat([z, a_flat], dim=-1))


class PGroup:
    def __init__(self, world, target_mode='ema', loss_kind='mse', pred_uses_action=True, device='cuda'):
        self.device = torch.device(device)
        self.world = world
        self.target_mode = target_mode
        self.loss_kind = loss_kind
        self.pred_uses_action = pred_uses_action
        self.bs = 128
        self.a_dim = 32 if pred_uses_action else 0  # 8 future steps x 4 torques = 32 floats

        torch.manual_seed(777)
        self.enc = EncMLP().to(self.device)
        self.tenc = EncMLP().to(self.device)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        self.pred = ActionPred(32, self.a_dim).to(self.device)
        self.opt = torch.optim.AdamW(list(self.enc.parameters()) + list(self.pred.parameters()),
                                     lr=1.5e-3, weight_decay=1e-4, capturable=True, foreach=True)
        self.hor_buf = torch.ones((), dtype=torch.long, device=self.device)
        self.ema_d = torch.full((), 0.99, device=self.device)
        self.ema_one_minus = torch.full((), 0.01, device=self.device)
        self.a_mask = torch.ones(8, device=self.device)
        self.step_buf = torch.zeros((), dtype=torch.long, device=self.device)
        self.arange_bs = torch.arange(self.bs, device=self.device)
        self.perm_idx = torch.randperm(41000, device=self.device) + 2000
        self.k_offsets = torch.arange(8, device=self.device)[None, :]
        self._capture()

    def get_a_seq(self, idx):
        a_pos = (idx[:, None] + self.k_offsets).reshape(-1)
        a_win = self.world['A'][a_pos].reshape(self.bs, 8, 4)
        return (a_win * self.a_mask[None, :, None]).reshape(self.bs, -1)

    def body(self):
        w = self.world
        self.opt.zero_grad(set_to_none=False)
        raw_pos = (self.step_buf * self.bs + self.arange_bs) % 40000
        idx = self.perm_idx[raw_pos]
        tpos = idx + self.hor_buf
        x0 = w['base_x'][idx] + w['eps'][idx] + w['spikes'][idx]
        xt = w['base_x'][tpos] + w['eps'][tpos] + w['spikes'][tpos]
        a_flat = self.get_a_seq(idx)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z = self.enc(x0)
            tgt = self.tenc(xt) if self.target_mode != 'sg' else self.enc(xt)
            out = self.pred(z, a_flat if self.pred_uses_action else torch.zeros(self.bs, 0, device=self.device))
        tf = tgt.float().detach()
        of = out.float()
        loss = (1.0 - F.cosine_similarity(of, tf, dim=-1)).mean() if self.loss_kind == 'cos' else F.mse_loss(of, tf)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.opt.param_groups[0]['params'], 2.0, foreach=True)
        self.opt.step()
        if self.target_mode == 'ema':
            with torch.no_grad():
                for pt, pe in zip(self.tenc.parameters(), self.enc.parameters()):
                    pt.mul_(self.ema_d).addcmul_(pe, self.ema_one_minus, value=1.0)
        return loss

    def _capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(5):
                self.body()
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            self.body()
        torch.cuda.synchronize()

    @torch.no_grad()
    def reset_state(self, seed, hor, ema):
        torch.manual_seed(seed)
        self.enc.load_state_dict(EncMLP().to(self.device).state_dict())
        if self.target_mode == 'fro':
            torch.manual_seed(4242)
            self.tenc.load_state_dict(EncMLP().to(self.device).state_dict())
        else:
            self.tenc.load_state_dict(self.enc.state_dict())
        torch.manual_seed(seed + 500)
        for mm in self.pred.modules():
            if isinstance(mm, nn.Linear):
                mm.reset_parameters()
        for st in self.opt.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    v.zero_()
        self.hor_buf.fill_(hor)
        self.ema_d.fill_(ema)
        self.ema_one_minus.fill_(1.0 - ema)
        mask = torch.zeros(8, device=self.device)
        mask[:min(hor, 8)] = 1.0
        self.a_mask.copy_(mask)

    def run_job(self, cfg, steps, seed):
        t0 = time.time()
        self.reset_state(seed=seed * 1000 + 31, hor=cfg['hor'], ema=cfg['ema'])
        self.enc.train(); self.pred.train()
        for step in range(steps):
            self.step_buf.fill_(step)
            self.g.replay()
        torch.cuda.synchronize()
        res = self.xray(cfg['hor'])
        res.update(dict(name=cfg['name'], seed=seed, sec=round(time.time() - t0, 2)))
        return res

    @torch.no_grad()
    def xray(self, hor):
        self.enc.eval(); self.pred.eval()
        w = self.world
        dev = self.device
        N = 4096
        pos = torch.linspace(55000, 62000, N, device=dev).long()
        K = hor
        x_ev = w['base_x'][pos] + w['eps'][pos] + w['spikes'][pos]
        xt_ev = w['base_x'][pos + K] + w['eps'][pos + K] + w['spikes'][pos + K]
        Z = self.enc(x_ev).float()
        tenc_fn = self.enc if self.target_mode == 'sg' else self.tenc
        Z_next = tenc_fn(xt_ev).float()

        a_win = w['A'][pos[:, None] + torch.arange(8, device=dev)[None, :]] * self.a_mask[None, :, None]
        a_flat = a_win.reshape(N, -1)
        zeros_a = torch.zeros_like(a_flat)
        perm = torch.randperm(N, device=dev)
        p_real = self.pred(Z, a_flat if self.pred_uses_action else torch.zeros(N, 0, device=dev)).float()
        p_shuf = self.pred(Z, a_flat[perm] if self.pred_uses_action else torch.zeros(N, 0, device=dev)).float()
        p_zero = self.pred(Z, zeros_a if self.pred_uses_action else torch.zeros(N, 0, device=dev)).float()

        half = N // 2
        e_real = (p_real[half:] - Z_next[half:]).pow(2).mean().item()
        e_shuf = (p_shuf[half:] - Z_next[half:]).pow(2).mean().item()
        e_zero = (p_zero[half:] - Z_next[half:]).pow(2).mean().item()
        gain_shuf = 1.0 - e_real / max(e_shuf, 1e-12)  # >0: true action sequence helps vs wrong actions
        gain_zero = 1.0 - e_real / max(e_zero, 1e-12)

        Zc = Z - Z.mean(0, keepdim=True)
        A_tr = torch.cat([Zc[:half], torch.ones(half, 1, device=dev)], 1)
        A_te = torch.cat([Zc[half:], torch.ones(N - half, 1, device=dev)], 1)
        reg = 5.0 * torch.eye(33, device=dev); reg[-1, -1] = 0.0

        def out_r2(Y):
            Yc = Y - Y[:half].mean(0, keepdim=True)
            Wm = torch.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ Yc[:half])
            pred = A_te @ Wm
            return float((1.0 - (Yc[half:] - pred).pow(2).sum(0) / Yc[half:].pow(2).sum(0).clamp_min(1e-6)).clamp(-1, 1).mean())

        r2_S = out_r2(w['S'][pos])
        r2_D = out_r2(w['D'][pos])

        M_y = w['M'][pos]
        oh = F.one_hot(M_y, 8).float()
        Wm = torch.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ oh[:half])
        pred_m = (A_te @ Wm).argmax(-1)
        lin_M = float((pred_m == M_y[half:]).float().mean())
        recalls = [round(float((pred_m[M_y[half:] == m] == m).float().mean()), 2) for m in range(8)]
        n_carved = sum(1 for r in recalls if r > 0.45)

        # Exact counterfactual action effect on physical S (real A vs zero A) vs model predicted S change
        a_seq_real = w['A'][pos[:, None] + torch.arange(K, device=dev)[None, :]]
        a_seq_zero = torch.zeros_like(a_seq_real)
        s_end_real = physics_rollout(w, w['X'][pos], w['V'][pos], w['M'][pos], a_seq_real)
        s_end_zero = physics_rollout(w, w['X'][pos], w['V'][pos], w['M'][pos], a_seq_zero)
        dS_true = (s_end_real - s_end_zero)[half:]
        # Decode predicted future latent to future S using ridge on (Z_next -> S[pos+K])
        Zn_mu = Z_next[:half].mean(0, keepdim=True)
        Zn_c = Z_next - Zn_mu
        At_tr = torch.cat([Zn_c[:half], torch.ones(half, 1, device=dev)], 1)
        reg_t = 5.0 * torch.eye(33, device=dev); reg_t[-1, -1] = 0
        S_fut = w['S'][pos + K]
        W_dec = torch.linalg.solve(At_tr.T @ At_tr + reg_t, At_tr.T @ (S_fut[:half] - S_fut[:half].mean(0)))
        dS_pred = ((p_real - p_zero) @ W_dec[:32])[half:]
        dS_pred_c = dS_pred - dS_pred.mean(0)
        dS_true_c = dS_true - dS_true.mean(0)
        cf_cos = float(F.cosine_similarity(dS_pred_c, dS_true_c, dim=-1).mean())
        cf_norm_ratio = float(dS_pred_c.norm() / dS_true_c.norm().clamp_min(1e-8))

        # Untrained encoder sanity baseline on first config not needed here (precomputed separately)
        sv = torch.linalg.svdvals(Zc)
        p = sv / sv.sum().clamp_min(1e-8)
        erank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))
        return dict(R2_S=round(r2_S, 4), R2_D=round(r2_D, 4), lin_M=round(lin_M, 4),
                    n_carved=n_carved, recalls=recalls,
                    gain_shuf=round(gain_shuf, 4), gain_zero=round(gain_zero, 4),
                    cf_cos=round(cf_cos, 4), cf_norm_ratio=round(cf_norm_ratio, 4),
                    erank=round(erank, 2))


def make_configs():
    cfgs = []

    def add(name, family, target_mode='ema', loss_kind='mse', pred_uses_action=True, hor=1, ema=0.99, act_period=12, act_scale=1.4):
        cfgs.append(dict(name=name, family=family, target_mode=target_mode, loss_kind=loss_kind,
                         pred_uses_action=pred_uses_action, hor=hor, ema=ema,
                         act_period=act_period, act_scale=act_scale))

    # EMA strength x horizon x with/without action
    for hor in (1, 4, 8):
        add(f'ema099_act_k{hor}', f'ema099_k{hor}', 'ema', 'mse', True, hor=hor, ema=0.99)
        add(f'ema099_noact_k{hor}', f'ema099_k{hor}', 'ema', 'mse', False, hor=hor, ema=0.99)
    add('ema095_act_k4', 'ema095', 'ema', 'mse', True, hor=4, ema=0.95)
    add('ema095_noact_k4', 'ema095', 'ema', 'mse', False, hor=4, ema=0.95)
    add('ema0999_act_k8', 'ema0999', 'ema', 'mse', True, hor=8, ema=0.999)

    # Fixed random ruler / stop-grad / cosine
    add('fro_mse_act_k4', 'fro', 'fro', 'mse', True, hor=4)
    add('fro_mse_noact_k4', 'fro', 'fro', 'mse', False, hor=4)
    add('fro_cos_act_k4', 'fro_cos', 'fro', 'cos', True, hor=4)
    add('fro_cos_noact_k4', 'fro_cos', 'fro', 'cos', False, hor=4)
    add('fro_cos_act_k8', 'fro_cos', 'fro', 'cos', True, hor=8)
    add('sg_act_k4', 'sg', 'sg', 'mse', True, hor=4)
    add('sg_act_k1', 'sg', 'sg', 'mse', True, hor=1)

    # Fast-changing actions (act_period=4: every 2 frames torque changes -> harder to ignore!)
    add('fastact_ema099_k4', 'fastact', 'ema', 'mse', True, hor=4, act_period=4)
    add('fastact_ema099_noact_k4', 'fastact', 'ema', 'mse', False, hor=4, act_period=4)
    add('fastact_fro_cos_k4', 'fastact_fro', 'fro', 'cos', True, hor=4, act_period=4)
    add('strongact_ema099_k8', 'strongact', 'ema', 'mse', True, hor=8, act_period=10, act_scale=3.0)
    add('strongact_noact_k8', 'strongact', 'ema', 'mse', False, hor=8, act_period=10, act_scale=3.0)
    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--seeds', type=int, default=4)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    # 1) Physics sanity check FIRST
    worlds = {}
    t0 = time.time()
    for key, kw in [('base', {}), ('fast', dict(act_period=4)), ('strong', dict(act_period=10, act_scale=3.0))]:
        w = build_pendulum_world('cuda', **kw)
        x = w['X'][:, 0]
        corr = torch.corrcoef(torch.stack([x[:-1], x[1:]]))[0, 1].item()
        sat = (w['S'][:, :6].abs() > 0.999).float().mean().item()
        pos = torch.linspace(55000, 60000, 1024, device='cuda').long()
        a_r = w['A'][pos[:, None] + torch.arange(8, device='cuda')[None, :]]
        s_r = physics_rollout(w, w['X'][pos], w['V'][pos], w['M'][pos], a_r)
        s_z = physics_rollout(w, w['X'][pos], w['V'][pos], w['M'][pos], torch.zeros_like(a_r))
        cf_disp = (s_r - s_z).pow(2).sum(-1).sqrt().mean().item()
        s_std = w['S'][:, :6].std(0).mean().item()
        print(f"SANITY {key}: corr(x_t,x_t+1)={corr:.4f} circle_saturated={sat:.4f} S_std={s_std:.3f} cf_displacement_RMS={cf_disp:.3f}", flush=True)
        assert corr > 0.85 and cf_disp > 0.3, 'Physics sanity check failed!'
        worlds[key] = w
    print(f'worlds built & verified in {time.time() - t0:.1f}s', flush=True)

    def wkey_for(c):
        if c['act_period'] == 4:
            return 'fast'
        if c['act_scale'] > 2.0:
            return 'strong'
        return 'base'

    cfgs = make_configs()
    if args.smoke:
        cfgs = [cfgs[0], cfgs[1], cfgs[7], cfgs[10], cfgs[-3]]
        steps, seeds = 300, 1
    else:
        steps, seeds = args.steps, args.seeds

    rows = []
    if OUT_JSON.exists() and not args.smoke:
        rows = json.loads(OUT_JSON.read_text(encoding='utf-8'))
    done = {(r['name'], r['seed']) for r in rows}

    groups = {}
    for c in cfgs:
        k = (wkey_for(c), c['target_mode'], c['loss_kind'], c['pred_uses_action'])
        groups.setdefault(k, []).append(c)

    for k, gc in groups.items():
        grp = PGroup(worlds[k[0]], target_mode=k[1], loss_kind=k[2], pred_uses_action=k[3])
        for c in gc:
            for s in range(seeds):
                if (c['name'], s) in done:
                    continue
                r = grp.run_job(c, steps, s)
                rows.append(r)
                done.add((c['name'], s))
                if not args.smoke:
                    tmp = OUT_JSON.with_suffix('.tmp')
                    tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
                    tmp.replace(OUT_JSON)
                print(f"{r['name']:26s} s{s} ({r['sec']}s) S={r['R2_S']:.3f} D={r['R2_D']:.3f} linM={r['lin_M']:.3f} "
                      f"carved={r['n_carved']} gShuf={r['gain_shuf']:+.4f} gZero={r['gain_zero']:+.4f} "
                      f"cfCos={r['cf_cos']:+.3f} cfRatio={r['cf_norm_ratio']:.2f} er={r['erank']}", flush=True)


if __name__ == '__main__':
    main()
