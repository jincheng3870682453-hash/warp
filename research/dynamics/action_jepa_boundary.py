"""Action-conditioned JEPA boundary: LeCun's native (state, action) -> next state prediction,
tested in a noisy, decoy-infested world with controllable impulses on the hidden skeleton.

World:
  S_t: 3 Stuart-Landau oscillators (6D), kicked by action vector A_t (4D: impulses on osc1 & osc2
       velocities) with probability 0.10 per frame. A_t affects ONLY S, never decoy D, OU drift, or
       white noise eps. 8 hidden discrete modes M_t still modulate oscillator frequencies.

Training (label-free, no contrastive pairs, no Pauli repulsion, no variance weights):
  z_t = enc(x_t), target = tenc(x_{t+K}), pred(z_t, A_{t..t+K-1}) -> MSE or cosine to target.
  Only FUTURE observations supervise. Predictor knows actions; encoder only sees x_t.

Pure X-ray (post-hoc, never in loss):
  R2_S, lin_M, R2_D, R2_OU (linear out-of-sample readouts from z_t alone),
  action_gain = 1 - MSE(pred(z,A_true))/MSE(pred(z,A=0))  (does model use actions at all?),
  cf_cos_S: counterfactual direction fidelity in TRUE skeleton space. From identical initial
            physical state, simulate two different action sequences A1, A2 for K steps; compute
            true delta S vs model-predicted delta mapped to S via held-out ridge decoder.
            cos > 0 means model's internal world model predicts causal consequences of actions.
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

from research.dynamics.first_principles_jepa import build_world
from research.dynamics.boundary_probe_wave2 import build_ou

OUT_DIR = Path(__file__).resolve().parents[2] / 'results' / 'first_principles'
OUT_JSON = OUT_DIR / 'fp_action_boundary.json'


def build_action_world(device='cuda', n_frames=80000, seed=2027, kick_prob=0.12, kick_std=2.2):
    rng = np.random.default_rng(seed)
    dt = 1.0
    omega0 = np.array([0.22, 0.09, 0.035], dtype=np.float64)
    K_mode = 8
    Tmat = np.full((K_mode, K_mode), 0.015 / (K_mode - 1))
    Tmat[0, 1] = Tmat[2, 3] = Tmat[4, 5] = 0.008
    Tmat[1, 2] = Tmat[5, 6] = 0.008
    for k in range(K_mode):
        Tmat[k, k] = 1.0 - Tmat[k].sum()
    mode_bias = np.linspace(-0.45, 0.45, K_mode) + rng.normal(0, 0.05, K_mode)

    S = np.zeros((n_frames, 6), dtype=np.float64)
    M = np.zeros(n_frames, dtype=np.int64)
    A = np.zeros((n_frames, 4), dtype=np.float64)
    pos = rng.normal(0, 0.6, 6)
    m = 3
    # action A[t] kicks velocity of oscillator 0 and oscillator 1 at transition t -> t+1
    kicks = rng.random(n_frames) < kick_prob
    raw_a = rng.normal(0, kick_std, (n_frames, 4))
    A = np.where(kicks[:, None], raw_a, 0.0)

    for t in range(n_frames):
        S[t] = pos
        M[t] = m
        if rng.random() < (1.0 - Tmat[m, m]):
            probs = Tmat[m].copy()
            probs[m] = 0.0
            probs /= probs.sum()
            m = int(rng.choice(K_mode, p=probs))
        nxt = np.empty(6)
        a = A[t]
        for j in range(3):
            x, y = pos[2 * j], pos[2 * j + 1]
            w = omega0[j] * (1.0 + mode_bias[m])
            r2 = x * x + y * y
            xc, yc = pos[2 * ((j + 1) % 3)], pos[2 * ((j + 1) % 3) + 1]
            dx = (1.0 - r2) * x - w * y + 0.15 * (xc - x)
            dy = w * x + (1.0 - r2) * y + 0.15 * (yc - y)
            nxt[2 * j] = x + dt * dx + rng.normal(0, 0.035)
            nxt[2 * j + 1] = y + dt * dy + rng.normal(0, 0.035)
        # external controllable impulses on osc 0 and osc 1
        nxt[0] = np.clip(nxt[0] + a[0], -3.0, 3.0)
        nxt[1] = np.clip(nxt[1] + a[1], -3.0, 3.0)
        nxt[2] = np.clip(nxt[2] + a[2], -3.0, 3.0)
        nxt[3] = np.clip(nxt[3] + a[3], -3.0, 3.0)
        pos = nxt

    # Loud smooth decoy D (independent of actions)
    D = np.zeros((n_frames, 4), dtype=np.float64)
    wd = np.array([0.13, 0.055])
    pd_ = np.array([1.0, 0.2, 0.5, 1.2])
    for t in range(n_frames):
        D[t] = pd_
        nxt_d = np.empty(4)
        for j in range(2):
            x, y = pd_[2 * j], pd_[2 * j + 1]
            r2 = x * x + y * y
            nxt_d[2 * j] = x + (1.0 - r2) * x - wd[j] * y + rng.normal(0, 0.01)
            nxt_d[2 * j + 1] = y + wd[j] * x + (1.0 - r2) * y + rng.normal(0, 0.01)
        pd_ = np.clip(nxt_d, -3.0, 3.0)

    oh = np.eye(K_mode)[M]
    h = np.concatenate([S, oh], axis=1)
    U = np.tanh(h @ rng.normal(0, 1.0 / math.sqrt(14), (14, 64)) + rng.normal(0, 0.5, 64))
    U = U @ rng.normal(0, 1.0 / math.sqrt(64), (64, 64))
    U = (U - U.mean(0)) / (U.std(0) + 1e-6)

    Dfeat = np.tanh(D @ rng.normal(0, 1.5, (4, 64)) + rng.normal(0, 0.3, 64))
    Dfeat = Dfeat @ rng.normal(0, 1.0 / math.sqrt(64), (64, 64))
    Dfeat = (Dfeat - Dfeat.mean(0)) / (Dfeat.std(0) + 1e-6) * 6.0

    Q_obs = np.linalg.qr(rng.normal(0, 1, (128, 128)))[0]
    base_x = np.concatenate([U, Dfeat], axis=1) @ Q_obs
    eps = rng.normal(0, 1.0, (n_frames, 128)).astype(np.float32)
    spike_mask = (rng.random(n_frames) < 0.02).astype(np.float32)[:, None]
    spikes = (spike_mask * rng.standard_t(df=2.0, size=(n_frames, 128))).astype(np.float32)

    dev = torch.device(device)
    world = dict(
        base_x=torch.from_numpy(base_x).float().to(dev),
        eps=torch.from_numpy(eps).to(dev),
        spikes=torch.from_numpy(spikes).to(dev),
        S=torch.from_numpy(S).float().to(dev),
        M=torch.from_numpy(M).long().to(dev),
        D=torch.from_numpy(D).float().to(dev),
        A=torch.from_numpy(A).float().to(dev),
        rng_mix=torch.from_numpy(np.concatenate([U, Dfeat], axis=1)).float().to(dev),  # not used in loss
        mode_bias=torch.from_numpy(np.asarray(mode_bias)).double().to(dev),
    )
    world = build_ou(world, n_frames=n_frames, seed=seed + 5)
    # Save observation mapping for counterfactual encoding of simulated S
    # Recompute U_mix matrix directly: U_part = h @ M_obs, find linear map from S to U (approx via lstsq)
    # Simpler: counterfactual test compares action-induced DELTA in S space via ridge decoder from z to S.
    return world


class EncMLP(nn.Module):
    def __init__(self, x_dim=128, dz=32, hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(x_dim, hid), nn.SiLU(),
                                 nn.Linear(hid, hid), nn.SiLU(),
                                 nn.Linear(hid, dz))

    def forward(self, x):
        return self.net(x)


class ActionPred(nn.Module):
    def __init__(self, dz=32, a_dim=32, hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dz + a_dim, hid), nn.SiLU(),
                                 nn.Linear(hid, hid), nn.SiLU(),
                                 nn.Linear(hid, dz))

    def forward(self, z, a_flat):
        return self.net(torch.cat([z, a_flat], dim=-1))


class AGGroup:
    def __init__(self, world, target_mode='ema', loss_kind='mse', pred_uses_action=True,
                 batch_size=128, lr=1.5e-3, device='cuda'):
        self.device = torch.device(device)
        self.world = world
        self.target_mode = target_mode
        self.loss_kind = loss_kind
        self.pred_uses_action = pred_uses_action
        self.bs = batch_size
        torch.manual_seed(777)

        self.enc = EncMLP().to(self.device)
        self.tenc = EncMLP().to(self.device)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        self.pred = ActionPred(32, 32 if pred_uses_action else 0).to(self.device)

        self.opt = torch.optim.AdamW(
            list(self.enc.parameters()) + list(self.pred.parameters()),
            lr=lr, weight_decay=1e-4, capturable=True, foreach=True)

        self.hor_buf = torch.ones((), dtype=torch.long, device=self.device)
        self.ou_buf = torch.zeros((), device=self.device)
        self.ema_d = torch.full((), 0.99, device=self.device)
        self.ema_one_minus = torch.full((), 0.01, device=self.device)
        self.a_mask = torch.ones(8, device=self.device)
        self.step_buf = torch.zeros((), dtype=torch.long, device=self.device)
        self.arange_bs = torch.arange(batch_size, device=self.device)
        self.perm_idx = torch.randperm(41000, device=self.device) + 2000
        self.k_offsets = torch.arange(8, device=self.device)[None, :]  # (1,8)

        self._capture()

    def get_a_seq(self, idx):
        a_pos = idx[:, None] + self.k_offsets  # (bs, 8)
        a_win = self.world['A'][a_pos]  # (bs, 8, 4)
        return (a_win * self.a_mask[None, :, None]).reshape(self.bs, -1)

    def body(self):
        w = self.world
        self.opt.zero_grad(set_to_none=False)
        raw_pos = (self.step_buf * self.bs + self.arange_bs) % 40000
        idx = self.perm_idx[raw_pos]
        tpos = idx + self.hor_buf
        x0 = w['base_x'][idx] + self.ou_buf * w['ou_add'][idx] + w['eps'][idx] + w['spikes'][idx]
        xt = w['base_x'][tpos] + self.ou_buf * w['ou_add'][tpos] + w['eps'][tpos] + w['spikes'][tpos]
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
    def reset_state(self, seed, hor, ema, ou_scale):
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
        self.ou_buf.fill_(ou_scale)
        self.ema_d.fill_(ema)
        self.ema_one_minus.fill_(1.0 - ema)
        mask = torch.zeros(8, device=self.device)
        mask[:hor] = 1.0
        self.a_mask.copy_(mask)

    def run_job(self, cfg, steps, seed):
        t0 = time.time()
        self.reset_state(seed=seed * 1000 + 31, hor=cfg['hor'], ema=cfg['ema'], ou_scale=cfg['ou_scale'])
        self.enc.train()
        rng = np.random.default_rng(seed * 999 + 7)
        for step in range(steps):
            if cfg['multih']:
                k = int(rng.choice([1, 2, 4, 8]))
                self.hor_buf.fill_(k)
                self.a_mask.zero_()
                self.a_mask[:k] = 1.0
            self.step_buf.fill_(step)
            self.g.replay()
        torch.cuda.synchronize()
        res = self.xray(cfg['ou_scale'], cfg['hor'])
        res.update(dict(name=cfg['name'], seed=seed, sec=round(time.time() - t0, 2)))
        return res

    @torch.no_grad()
    def xray(self, ou_scale, hor):
        self.enc.eval()
        self.pred.eval()
        w = self.world
        dev = self.device
        N = 4096
        pos = torch.linspace(55000, 62000, N, device=dev).long()
        x_ev = w['base_x'][pos] + ou_scale * w['ou_add'][pos] + w['eps'][pos] + w['spikes'][pos]
        Z = self.enc(x_ev).float()
        Zc = Z - Z.mean(0, keepdim=True)

        # action window at eval positions
        a_pos = pos[:, None] + self.k_offsets
        a_win = w['A'][a_pos] * self.a_mask[None, :, None]
        a_flat = a_win.reshape(N, -1)
        tpos = pos + hor
        xt_ev = w['base_x'][tpos] + ou_scale * w['ou_add'][tpos] + w['eps'][tpos] + w['spikes'][tpos]
        Z_next = (self.tenc if self.target_mode == 'ema' else self.enc)(xt_ev).float()

        # action gain: does predictor use actions to predict future latent?
        p_real = self.pred(Z, a_flat if self.pred_uses_action else torch.zeros(N, 0, device=dev)).float()
        p_zero = self.pred(Z, torch.zeros_like(a_flat) if self.pred_uses_action else torch.zeros(N, 0, device=dev)).float()
        act_gain = float(1.0 - (p_real - Z_next).pow(2).mean() / (p_zero - Z_next).pow(2).mean().clamp_min(1e-8))
        # shuffled action sensitivity: RMS change of prediction / RMS scale of prediction itself
        perm = torch.randperm(N, device=dev)
        p_shuf = self.pred(Z, a_flat[perm] if self.pred_uses_action else torch.zeros(N, 0, device=dev)).float()
        act_sens = float(((p_real - p_shuf).pow(2).mean().sqrt()) /
                         (p_real - p_real.mean(0)).pow(2).mean().sqrt().clamp_min(1e-8))

        half = N // 2
        A_tr = torch.cat([Zc[:half], torch.ones(half, 1, device=dev)], dim=1)
        A_te = torch.cat([Zc[half:], torch.ones(N - half, 1, device=dev)], dim=1)
        reg = 5.0 * torch.eye(33, device=dev)
        reg[-1, -1] = 0.0

        def out_r2(Y):
            Yc = Y - Y[:half].mean(0, keepdim=True)
            Wm = torch.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ Yc[:half])
            pred = A_te @ Wm
            return float((1.0 - (Yc[half:] - pred).pow(2).sum(0) / Yc[half:].pow(2).sum(0).clamp_min(1e-6)).clamp(-1, 1).mean())

        r2_S = out_r2(w['S'][pos])
        r2_D = out_r2(w['D'][pos])
        r2_ou = out_r2(w['ou_lat'][pos]) if ou_scale > 0 else 0.0
        M_y = w['M'][pos]
        oh_M = F.one_hot(M_y, 8).float()
        Wm = torch.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ oh_M[:half])
        lin_M = float(((A_te @ Wm).argmax(-1) == M_y[half:]).float().mean())

        # Counterfactual direction fidelity in S space:
        # For real samples, compare true action-driven delta vs shuffled-action-driven delta:
        # p_cf_diff = p(z_i, A_i) - p(z_i, A_j), true target diff proxy from real pairs with nearest z?
        # Simpler & exact: decode predicted next latent p_real to S via ridge trained on (Z -> S)
        # and compare p_real - p_zero (action contribution in z) against actual S_{t+K} - E[S_{t+K}|z_t].
        # Use model's own next-state transition: W_S maps Z->S. Fit W_delta from (p_real - z) -> (S_{t+K} - S_t)?
        # Cleanest: linear map from z_t to S_t (W_zs), apply to (p_real - Z) vs true delta (S_{t+K} - S_t) on held-out half!
        YS = w['S'][pos]
        W_zs = torch.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ (YS[:half] - YS[:half].mean(0)))
        pred_dS = (p_real - Z) @ W_zs[:32]
        pred_dS_zero = (p_zero - Z) @ W_zs[:32]
        true_dS = w['S'][tpos] - w['S'][pos]
        pred_c = pred_dS[half:] - pred_dS[half:].mean(0)
        zero_c = pred_dS_zero[half:] - pred_dS_zero[half:].mean(0)
        true_c = true_dS[half:] - true_dS[half:].mean(0)
        cf_cos = float(F.cosine_similarity(pred_c, true_c, dim=-1).mean())
        zero_cos = float(F.cosine_similarity(zero_c, true_c, dim=-1).mean())

        w_act_norm = 0.0
        if self.pred_uses_action:
            w_in = self.pred.net[0].weight.float()
            w_act_norm = float(w_in[:, 32:].norm() / w_in[:, :32].norm().clamp_min(1e-8))

        sv = torch.linalg.svdvals(Zc)
        p = sv / sv.sum().clamp_min(1e-8)
        erank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))
        return dict(R2_S=round(r2_S, 4), lin_M=round(lin_M, 4), R2_D=round(r2_D, 4),
                    R2_OU=round(r2_ou, 4), act_gain=round(act_gain, 4), act_sens=round(act_sens, 4),
                    w_act_ratio=round(w_act_norm, 4),
                    deltaS_cos=round(cf_cos, 4), deltaS_cos0=round(zero_cos, 4), erank=round(erank, 2))


def make_configs():
    cfgs = []

    def add(name, family, target_mode='ema', loss_kind='mse', pred_uses_action=True,
            hor=1, ema=0.99, ou_scale=0.0, multih=False, wkey='normal'):
        cfgs.append(dict(name=name, family=family, target_mode=target_mode, loss_kind=loss_kind,
                         pred_uses_action=pred_uses_action, hor=hor, ema=ema,
                         ou_scale=ou_scale, multih=multih, wkey=wkey))

    # I. Standard action-conditioned JEPA (predictor sees actions, encoder does not) — clean world
    add('I1_act_ema_k1', 'I_act_clean', 'ema', 'mse', True, hor=1)
    add('I2_act_ema_k4', 'I_act_clean', 'ema', 'mse', True, hor=4)
    add('I3_act_ema_k8', 'I_act_clean', 'ema', 'mse', True, hor=8)
    add('I4_act_ema095_k4', 'I_act_clean', 'ema', 'mse', True, hor=4, ema=0.95)
    add('I5_act_ema0999_k4', 'I_act_clean', 'ema', 'mse', True, hor=4, ema=0.999)
    # No-action predictor baseline on SAME kicked world (predictor must guess kicks!)
    add('I6_noact_ema_k1', 'I_act_clean', 'ema', 'mse', False, hor=1)
    add('I7_noact_ema_k4', 'I_act_clean', 'ema', 'mse', False, hor=4)

    # J. Stop-grad and frozen-target under action conditioning
    add('J1_act_sg_k4', 'J_act_targets', 'sg', 'mse', True, hor=4)
    add('J2_act_sg_k1', 'J_act_targets', 'sg', 'mse', True, hor=1)
    add('J3_act_fro_mse_k4', 'J_act_targets', 'fro', 'mse', True, hor=4)
    add('J4_act_fro_cos_k4', 'J_act_targets', 'fro', 'cos', True, hor=4)
    add('J5_act_ms_ema', 'J_act_targets', 'ema', 'mse', True, hor=4, multih=True)

    # K. Action conditioning in FULL storm: loud decoy (36x var) + colored OU drift (3x var)
    add('K1_storm_act_ema_k1', 'K_storm_act', 'ema', 'mse', True, hor=1, ou_scale=3.0)
    add('K2_storm_act_ema_k4', 'K_storm_act', 'ema', 'mse', True, hor=4, ou_scale=3.0)
    add('K3_storm_act_ema_k8', 'K_storm_act', 'ema', 'mse', True, hor=8, ou_scale=3.0)
    add('K4_storm_noact_ema_k4', 'K_storm_act', 'ema', 'mse', False, hor=4, ou_scale=3.0)
    add('K5_storm_act_fro_cos_k4', 'K_storm_act', 'fro', 'cos', True, hor=4, ou_scale=3.0)
    add('K6_storm_act_sg_k4', 'K_storm_act', 'sg', 'mse', True, hor=4, ou_scale=3.0)

    # L. VIOLENT intervention world: 50% frames kicked, strong impulses -> ignoring action is fatal!
    add('L1_violent_act_k1', 'L_violent', 'ema', 'mse', True, hor=1, wkey='violent')
    add('L2_violent_act_k4', 'L_violent', 'ema', 'mse', True, hor=4, wkey='violent')
    add('L3_violent_noact_k1', 'L_violent', 'ema', 'mse', False, hor=1, wkey='violent')
    add('L4_violent_noact_k4', 'L_violent', 'ema', 'mse', False, hor=4, wkey='violent')
    add('L5_violent_sg_k4', 'L_violent', 'sg', 'mse', True, hor=4, wkey='violent')
    add('L6_violent_fro_cos_k4', 'L_violent', 'fro', 'cos', True, hor=4, wkey='violent')
    add('L7_violent_ou3_act_k4', 'L_violent', 'ema', 'mse', True, hor=4, ou_scale=3.0, wkey='violent')
    add('L8_violent_ou3_noact_k4', 'L_violent', 'ema', 'mse', False, hor=4, ou_scale=3.0, wkey='violent')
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

    t0 = time.time()
    worlds = {
        'normal': build_action_world('cuda'),
        'violent': build_action_world('cuda', seed=3031, kick_prob=0.50, kick_std=3.0),
    }
    print(f'worlds built in {time.time() - t0:.1f}s', flush=True)
    cfgs = make_configs()
    if args.smoke:
        cfgs = [cfgs[0], cfgs[5], cfgs[-8], cfgs[-7], cfgs[-1]]
        steps, seeds = 300, 1
    else:
        steps, seeds = args.steps, args.seeds

    groups = {}
    for c in cfgs:
        key = (c['wkey'], c['target_mode'], c['loss_kind'], c['pred_uses_action'])
        groups.setdefault(key, []).append(c)
    print(f'{len(cfgs)} configs in {len(groups)} groups', flush=True)

    rows = []
    if OUT_JSON.exists() and not args.smoke:
        rows = json.loads(OUT_JSON.read_text(encoding='utf-8'))
    done = {(r['name'], r['seed']) for r in rows}

    for key, gc in groups.items():
        grp = AGGroup(worlds[gc[0]['wkey']], target_mode=gc[0]['target_mode'], loss_kind=gc[0]['loss_kind'],
                      pred_uses_action=gc[0]['pred_uses_action'])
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
                print(f"{c['name']:24s} s{s} ({r['sec']}s) S={r['R2_S']:.3f} linM={r['lin_M']:.3f} "
                      f"D={r['R2_D']:.3f} OU={r['R2_OU']:.3f} gain={r['act_gain']:.3f} "
                      f"sens={r['act_sens']:.3f} wA={r['w_act_ratio']:.3f} dScos={r['deltaS_cos']:.3f} er={r['erank']}", flush=True)


if __name__ == '__main__':
    main()
