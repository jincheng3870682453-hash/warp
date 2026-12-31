"""Test where physics knowledge lives in action-conditioned JEPA:
Part A: Probe encoder Z, predictor output p_real, and target Z_next (linear + MLP probes).
Part B: Replace MLP predictor with pure LINEAR predictor (subspace/Koopman constraint):
        z_{t+K} = W_z z_t + W_a a_{t..t+K}; test if forcing linear transition forces physics into Z.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.dynamics.action_physics_v2 import build_pendulum_world, EncMLP, ActionPred, PGroup, make_configs, physics_rollout

OUT = Path(__file__).resolve().parents[2] / 'results/first_principles'


def mlp_r2(Ztr, Ytr, Zte, Yte, epochs=150):
    Zmu, Zsd = Ztr.mean(0), Ztr.std(0) + 1e-6
    Ztr_s = (Ztr - Zmu) / Zsd
    Zte_s = (Zte - Zmu) / Zsd
    Ymu = Ytr.mean(0)
    Ysd = Ytr.std(0) + 1e-6
    Ytr_s = (Ytr - Ymu) / Ysd
    net = nn.Sequential(nn.Linear(Ztr.shape[1], 64), nn.SiLU(), nn.Linear(64, Ytr.shape[1])).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=5e-4, weight_decay=1e-3)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(net(Ztr_s), Ytr_s)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    with torch.no_grad():
        p = net(Zte_s) * Ysd + Ymu
        r2 = 1.0 - (p - Yte).pow(2).sum(0) / (Yte - Ymu).pow(2).sum(0).clamp_min(1e-6)
        return float(r2.clamp(-1, 1).mean())


def probes(grp, hor):
    w = grp.world
    dev = grp.device
    N = 4096
    pos = torch.linspace(55000, 62000, N, device=dev).long()
    x_ev = w['base_x'][pos] + w['eps'][pos] + w['spikes'][pos]
    xt_ev = w['base_x'][pos + hor] + w['eps'][pos + hor] + w['spikes'][pos + hor]
    with torch.no_grad():
        Z = grp.enc(x_ev).float().detach()
        tenc_fn = grp.enc if grp.target_mode == 'sg' else grp.tenc
        Z_next = tenc_fn(xt_ev).float().detach()
        a_win = w['A'][pos[:, None] + torch.arange(8, device=dev)[None, :]] * grp.a_mask[None, :, None]
        a_flat = a_win.reshape(N, -1)
        p_real = grp.pred(Z, a_flat if grp.pred_uses_action else torch.zeros(N, 0, device=dev)).float().detach()

    half = N // 2
    def lin_r2(Feat, Y):
        mu = Feat[:half].mean(0, keepdim=True)
        Fc = Feat - mu
        A = torch.cat([Fc[:half], torch.ones(half, 1, device=dev)], 1)
        B = torch.cat([Fc[half:], torch.ones(N - half, 1, device=dev)], 1)
        reg = 5.0 * torch.eye(Fc.shape[1] + 1, device=dev); reg[-1, -1] = 0
        W = torch.linalg.solve(A.T @ A + reg, A.T @ Y[:half])
        p = B @ W
        return float((1.0 - (Y[half:] - p).pow(2).sum(0) / Y[half:].pow(2).sum(0).clamp_min(1e-6)).mean())

    S_now = w['S'][pos]
    S_fut = w['S'][pos + hor]
    out = dict(
        linS_Z=round(lin_r2(Z, S_now), 4),
        linS_p=round(lin_r2(p_real, S_fut), 4),
        linS_Znext=round(lin_r2(Z_next, S_fut), 4),
        linD_p=round(lin_r2(p_real, w['D'][pos + hor]), 4),
        linX_Z=round(lin_r2(Z, w['X'][pos]), 4),
        linV_Z=round(lin_r2(Z, w['V'][pos]), 4),
        linAngle_Z=round(lin_r2(Z, torch.cat([w['X'][pos], w['V'][pos]], -1)), 4),
    )
    # non-linear MLP for mode classification from Z
    net = nn.Sequential(nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 8)).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    oh = F.one_hot(w['M'][pos], 8).float()
    for _ in range(250):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(Z[:half]), oh[:half].argmax(-1))
        loss.backward()
        opt.step()
    with torch.no_grad():
        out['mlpM_Z'] = round(float((net(Z[half:]).argmax(-1) == w['M'][pos[half:]]).float().mean()), 4)
    return out


class LinPredMod(nn.Module):
    def __init__(self, a_dim):
        super().__init__()
        self.W = nn.Parameter(torch.randn(32, 32 + a_dim) * 0.02)

    def forward(self, z, a_flat):
        if a_flat.shape[1] == 0:
            return z @ self.W[:, :32].T
        return torch.cat([z, a_flat], dim=-1) @ self.W.T


class LinGroup(PGroup):
    def __init__(self, world, target_mode='ema', loss_kind='mse', pred_uses_action=True, device='cuda'):
        self.device = torch.device(device)
        self.world = world
        self.target_mode = target_mode
        self.loss_kind = loss_kind
        self.pred_uses_action = pred_uses_action
        self.bs = 128
        self.a_dim = 32 if pred_uses_action else 0

        torch.manual_seed(777)
        self.enc = EncMLP().to(self.device)
        self.tenc = EncMLP().to(self.device)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        # Pure linear predictor (no nonlinearity, no bias: state-space map on [z, a])
        self.pred = LinPredMod(self.a_dim).to(self.device)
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
        self.pred.W.copy_(torch.randn_like(self.pred.W) * 0.02)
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


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    w = build_pendulum_world('cuda')
    all_cfgs = {c['name']: c for c in make_configs()}
    rows = []

    # Part A: where does knowledge live in MLP-predictor models?
    print('=== PART A: knowledge location probes ===', flush=True)
    for name in ['ema095_act_k4', 'ema099_act_k1', 'ema099_act_k4']:
        cfg = all_cfgs[name]
        grp = PGroup(w, target_mode=cfg['target_mode'], loss_kind=cfg['loss_kind'],
                     pred_uses_action=cfg['pred_uses_action'])
        for seed in [0, 1]:
            r0 = grp.run_job(cfg, 4000, seed)
            pr = probes(grp, cfg['hor'])
            r = dict(part='A', name=name, seed=seed, R2_D=r0['R2_D'], cf_cos=r0['cf_cos'], **pr)
            rows.append(r)
            print(name, 's', seed, pr, 'R2_D=', r0['R2_D'], flush=True)

    # Part B: pure linear predictor sweep
    print('=== PART B: linear predictor constraint ===', flush=True)
    lin_cfgs = []
    for target_mode, loss_kind, ema in [('ema', 'mse', 0.99), ('ema', 'mse', 0.95), ('fro', 'cos', 0.99), ('sg', 'mse', 0.0)]:
        for hor in (1, 4):
            for uses_a in (True, False):
                lin_cfgs.append(dict(name=f'lin_{target_mode}{ema if target_mode=="ema" else ""}_{loss_kind}_{"act" if uses_a else "noact"}_k{hor}',
                                     target_mode=target_mode, loss_kind=loss_kind, pred_uses_action=uses_a, hor=hor, ema=ema))
    for cfg in lin_cfgs:
        grp = LinGroup(w, target_mode=cfg['target_mode'], loss_kind=cfg['loss_kind'],
                       pred_uses_action=cfg['pred_uses_action'])
        for seed in range(4):
            r0 = grp.run_job(cfg, 4000, seed)
            pr = probes(grp, cfg['hor']) if seed < 2 else {}
            r = dict(part='B', **r0)
            for k, v in pr.items():
                if k not in r:
                    r[k] = v
            rows.append(r)
            extra = f" X={r.get('linX_Z',0):.3f} V={r.get('linV_Z',0):.3f}" if pr else ''
            print(f"{cfg['name']:32s} s{seed} S={r0['R2_S']:.3f} D={r0['R2_D']:.3f} linM={r0['lin_M']:.3f} "
                  f"gShuf={r0['gain_shuf']:+.3f} cfCos={r0['cf_cos']:+.3f} cfRat={r0['cf_norm_ratio']:.2f} er={r0['erank']}{extra}", flush=True)

    (OUT / 'predictor_brain_probes.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
    print('saved predictor_brain_probes.json', flush=True)


if __name__ == '__main__':
    main()
