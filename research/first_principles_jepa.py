"""First-principles label-free JEPA in a noisy, decoy-infested, unstructured world.

Core question (no labels, no augmentation pairs, no ground-truth targets in loss):
In a messy world where the true signal is 36x smaller in variance than an irrelevant
but smooth/predictable decoy, and observation noise can be huge and time-varying,
what fundamental mechanism makes a purely predictive system carve TRUE causal
structure out of noise instead of collapsing OR getting hijacked by loud decoys?

Training never sees labels S / M / D. Ground truth is ONLY used post-hoc as an X-ray
(ridge R2 on held-out frames for hidden skeleton S, regime M, and decoy D).
Everything runs on G: drive; outputs under results/first_principles/.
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

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'results' / 'first_principles'

# ---------------------------------------------------------------------------
# 1. The unstructured world (generated once on CPU with numpy, moved to GPU)
# ---------------------------------------------------------------------------

def build_world(device, n_frames=80000, seed=2026):
    rng = np.random.default_rng(seed)
    dt = 1.0
    # 3 Stuart-Landau oscillators: (x,y) pairs -> 6 hidden continuous dims
    omega0 = np.array([0.22, 0.09, 0.035], dtype=np.float64)
    # 8 sticky hidden regimes with non-uniform transition graph
    K_mode = 8
    Tmat = np.full((K_mode, K_mode), 0.015 / (K_mode - 1))
    # make specific transitions more likely (structured non-uniform graph)
    Tmat[0, 1] = Tmat[2, 3] = Tmat[4, 5] = 0.008
    Tmat[1, 2] = Tmat[5, 6] = 0.008
    for k in range(K_mode):
        Tmat[k, k] = 1.0 - Tmat[k].sum()
    # mode frequency modulation in [-0.45, +0.45]
    mode_bias = np.linspace(-0.45, 0.45, K_mode) + rng.normal(0, 0.05, K_mode)

    S = np.zeros((n_frames, 6), dtype=np.float64)
    M = np.zeros(n_frames, dtype=np.int64)
    pos = rng.normal(0, 0.6, 6)
    m = 3
    for t in range(n_frames):
        S[t] = pos
        M[t] = m
        # advance hidden Markov mode
        if rng.random() < (1.0 - Tmat[m, m]):
            probs = Tmat[m].copy()
            probs[m] = 0.0
            probs /= probs.sum()
            m = int(rng.choice(K_mode, p=probs))
        nxt = np.empty(6)
        for j in range(3):
            x, y = pos[2 * j], pos[2 * j + 1]
            w = omega0[j] * (1.0 + mode_bias[m])
            r2 = x * x + y * y
            # weak cross-coupling from another oscillator
            xc, yc = pos[2 * ((j + 1) % 3)], pos[2 * ((j + 1) % 3) + 1]
            dx = (1.0 - r2) * x - w * y + 0.15 * (xc - x)
            dy = w * x + (1.0 - r2) * y + 0.15 * (yc - y)
            nxt[2 * j] = x + dt * dx + rng.normal(0, 0.035)
            nxt[2 * j + 1] = y + dt * dy + rng.normal(0, 0.035)
        pos = np.clip(nxt, -3.0, 3.0)

    # 2 huge decoy oscillators (smooth, locally predictable, ZERO relation to S or M)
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

    # Signal features: 14 true dims -> 64 nonlinear features -> orthogonal mix, unit std per channel
    oh = np.eye(K_mode)[M]
    h = np.concatenate([S, oh], axis=1)  # (N, 14)
    W1 = rng.normal(0, 1.0 / math.sqrt(14), (14, 64))
    b1 = rng.normal(0, 0.5, 64)
    U = np.tanh(h @ W1 + b1)
    U = U @ rng.normal(0, 1.0 / math.sqrt(64), (64, 64))
    U = (U - U.mean(0)) / (U.std(0) + 1e-6)  # unit variance signal

    # Decoy features: 4 decoy dims -> 64 dims, then scaled to std = 6.0 (36x variance of signal!)
    dec = pd_ @ np.zeros((4, 1))  # placeholder no-op
    Dfeat = np.tanh(D @ rng.normal(0, 1.5, (4, 64)) + rng.normal(0, 0.3, 64))
    Dfeat = Dfeat @ rng.normal(0, 1.0 / math.sqrt(64), (64, 64))
    Dfeat = (Dfeat - Dfeat.mean(0)) / (Dfeat.std(0) + 1e-6) * 6.0  # 36x variance!

    # Mix signal and decoy into 128 observed channels via orthogonal matrix
    Q_obs = np.linalg.qr(rng.normal(0, 1, (128, 128)))[0]
    base_x = np.concatenate([U, Dfeat], axis=1) @ Q_obs  # (N, 128)

    # Fixed unit-variance Gaussian noise table (scaled by temperature schedule T(step))
    eps = rng.normal(0, 1.0, (n_frames, 128)).astype(np.float32)
    # Rare heavy-tailed spikes (fixed 2% of frames, amplitude 15x)
    spike_mask = (rng.random(n_frames) < 0.02).astype(np.float32)[:, None]
    spikes = (spike_mask * rng.standard_t(df=2.0, size=(n_frames, 128))).astype(np.float32)

    dev = torch.device(device)
    return dict(
        base_x=torch.from_numpy(base_x).float().to(dev),
        eps=torch.from_numpy(eps).to(dev),
        spikes=torch.from_numpy(spikes).to(dev),
        S=torch.from_numpy(S).float().to(dev),
        M=torch.from_numpy(M).long().to(dev),
        D=torch.from_numpy(D).float().to(dev),
    )


# ---------------------------------------------------------------------------
# 2. Model (label-free MLP encoder + target encoder + predictive mean/std head)
# ---------------------------------------------------------------------------

class PlainJEPA(nn.Module):
    def __init__(self, x_dim=128, dz=32, hid=256):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(x_dim, hid), nn.SiLU(),
            nn.Linear(hid, hid), nn.SiLU(),
            nn.Linear(hid, dz),
        )
        self.tenc = copy.deepcopy(self.enc)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        self.pred = nn.Sequential(
            nn.Linear(dz, hid), nn.SiLU(),
            nn.Linear(hid, 2 * dz),
        )

    def encode(self, x, target=False):
        return (self.tenc if target else self.enc)(x)


# ---------------------------------------------------------------------------
# 3. Loss catalogue (all label-free, all fixed-shape CUDA-Graph safe)
# ---------------------------------------------------------------------------

def compute_loss(mode, w1, pred_mu, pred_ls, tgt, z, noise_tab, arange_bs, step_buf):
    tgt = tgt.float().detach()
    z = z.float()
    pm = pred_mu.float()
    mse = F.mse_loss(pm, tgt)

    if mode == 'mse':
        return mse
    if mode == 'rel_mse':
        scale = tgt.var(dim=0, unbiased=False).mean().detach().clamp_min(1e-3)
        return mse / scale
    if mode == 'cos':
        return 1.0 - F.cosine_similarity(pm, tgt, dim=-1).mean()
    if mode == 'vfe':
        s = pred_ls.float().clamp(-6.0, 4.0)
        err2 = (pm - tgt).pow(2)
        return (0.5 * err2 * torch.exp(-2.0 * s).mean(-1) + s.mean(-1)).mean()
    if mode.startswith('pauli') or mode == 'vfe_pauli':
        d0 = float(w1.item())  # diameter passed via GPU scalar buffer w1
        # extra params encoded in mode string? Pass trap/rep weights via fixed globals below
        trap_k, rep_w = PAULI_PARAMS[mode]
        d = torch.cdist(z, z)
        d = d + torch.eye(z.shape[0], device=z.device) * d0
        rep = F.relu(d0 - d).pow(2).mean()
        trap = z.pow(2).mean()
        pred_part = (0.5 * (pm - tgt).pow(2).mean(-1) * 10.0).mean() if mode == 'vfe_pauli' else mse
        if mode == 'vfe_pauli':
            s = pred_ls.float().clamp(-6.0, 4.0)
            pred_part = (0.5 * (pm - tgt).pow(2) * torch.exp(-2.0 * s)).mean(-1).mean() + s.mean(-1).mean()
        return pred_part + rep_w * rep + trap_k * trap
    if mode == 'denoise':
        # noise_tab holds fixed pseudo-Gaussian noise of shape (Ntab, dz); w1 = sigma_d
        idx = (step_buf * 131 + arange_bs[:, None]) % noise_tab.shape[0]
        nz = noise_tab[idx]
        z_noisy = z + w1 * nz
        # denoising prediction reuses pred head? pred head input dim = dz -> forward outside capture?
        raise RuntimeError('denoise handled by mode flag in body')
    if mode == 'nce':
        from warp import predictive_infonce
        return mse + 3.0 * predictive_infonce(pm, tgt, soft=False)
    raise ValueError(f'unknown mode {mode}')


PAULI_PARAMS = {
    'pauli': (2e-3, 2.0),        # default (trap_k, rep_w)
    'pauli_low': (1e-3, 1.0),    # low packing -> fluid/gas?
    'pauli_high': (5e-3, 3.0),   # high pressure -> crystal?
    'pauli_dense': (1e-2, 5.0),  # overpacked -> glass/amorphous?
    'vfe_pauli': (3e-3, 2.0),
}


class FPModel(PlainJEPA):
    def forward_latents(self, x_cur, z_in):
        return self.pred(z_in)


class FPEngine:
    MODES = ['mse', 'rel_mse', 'cos', 'vfe', 'pauli', 'pauli_low', 'pauli_high', 'pauli_dense',
             'vfe_pauli', 'denoise', 'nce']

    def __init__(self, world, device='cuda', dz=32, batch_size=128, lr=1.5e-3, max_steps=4000):
        self.device = torch.device(device)
        self.dz = dz
        self.bs = batch_size
        self.lr = lr
        self.world = world
        self.max_steps = max_steps

        torch.manual_seed(123)
        self.model = PlainJEPA(128, dz).to(self.device)
        self.opt = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=lr, weight_decay=1e-4, capturable=True, foreach=True)

        # GPU static buffers
        self.w1 = torch.zeros((), device=self.device)          # diameter / noise std
        self.ema_d = torch.zeros((), device=self.device)       # EMA decay
        self.step_buf = torch.zeros((), dtype=torch.long, device=self.device)
        self.seed_buf = torch.zeros((), dtype=torch.long, device=self.device)
        self.arange_bs = torch.arange(batch_size, device=self.device)
        self.perm_idx = torch.randperm(45000, device=self.device)
        self.noise_tab = torch.randn(4096, dz, device=self.device)

        # Temperature schedule table (read from GPU by index -> no CPU sync)
        self.t_table = torch.ones(max_steps + 10, device=self.device)
        self.temp_mode = 0  # 0=constant T=1; 1=exp anneal 10->0.3; 2=quench; 3=constant hot 10

        # Snapshot init weights for exact in-place reset
        self.init_sd = copy.deepcopy(self.model.state_dict())

        # Capture one graph per mode
        self.graphs = {}
        self._capture_all()

    def reset_state(self, init_seed=0):
        torch.manual_seed(init_seed)
        fresh = PlainJEPA(128, self.dz)
        # fresh seed state dict (different init per seed!)
        self.model.load_state_dict(fresh.state_dict())
        del fresh
        # ensure target encoder identical to encoder at step 0
        for pt, pe in zip(self.model.tenc.parameters(), self.model.enc.parameters()):
            pt.data.copy_(pe.data)
        for p in self.opt.param_groups[0]['params']:
            st = self.opt.state[p]
            if st:
                st['exp_avg'].zero_()
                st['exp_avg_sq'].zero_()
                st['step'].zero_()
        self.seed_buf.fill_(int(init_seed) * 37 + 11)

    def set_temp_schedule(self, temp_kind, steps):
        t = torch.arange(max(self.max_steps + 10, steps + 10), device=self.device).float()
        if temp_kind == 'const1':
            tab = torch.ones_like(t)
        elif temp_kind == 'anneal':
            # exponential cooling from T=10 to T=0.3 over `steps`
            frac = (t / float(steps)).clamp(0.0, 1.0)
            tab = 10.0 * ((0.3 / 10.0) ** frac)
        elif temp_kind == 'quench':
            # stay at hot T=8 until 60% of steps, then suddenly drop to T=0.3
            tab = torch.where(t < 0.6 * steps, torch.full_like(t, 8.0), torch.full_like(t, 0.3))
        elif temp_kind == 'hot':
            tab = torch.full_like(t, 8.0)
        else:
            raise ValueError(temp_kind)
        self.t_table[:len(tab)].copy_(tab)
        self.t_table[len(tab):].fill_(float(tab[-1]))

    def _loss_for(self, mode):
        w = self.world
        # shuffled epoch indexing (no labels involved)
        raw_pos = (self.step_buf * self.bs + self.arange_bs) % 45000
        idx = self.perm_idx[raw_pos]
        tpos = self.step_buf.clamp(max=self.t_table.numel() - 1).view(1)
        T_now = torch.index_select(self.t_table, 0, tpos).squeeze(0)

        x_t = w['base_x'][idx] + T_now * w['eps'][idx] + w['spikes'][idx]
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z = self.model.encode(x_t, target=False)
        zf = z.float()

        if mode == 'denoise':
            nidx = (self.step_buf * 131 + self.arange_bs) % self.noise_tab.shape[0]
            nz = self.noise_tab[nidx]
            assert nz.shape == zf.shape, (nz.shape, zf.shape)
            z_in = zf + self.w1 * nz
        else:
            z_in = z

        # horizon: use GPU horizon buffer so one graph per loss mode suffices!
        tgt_idx = (idx + self.hor_buf) % (w['base_x'].shape[0] - 100)
        x_tg = w['base_x'][tgt_idx] + T_now * w['eps'][tgt_idx] + w['spikes'][tgt_idx]
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            tgt = self.model.encode(x_tg, target=True)
            out = self.model.pred(z_in)

        pred_mu, pred_ls = out.chunk(2, dim=-1)
        tgt_f = tgt.float().detach()
        pm = pred_mu.float()
        assert pm.shape == tgt_f.shape, f'pm {pm.shape} != tgt {tgt_f.shape}'
        mse = F.mse_loss(pm, tgt_f)

        if mode == 'mse':
            loss = mse
        elif mode == 'rel_mse':
            scale = tgt_f.var(dim=0, unbiased=False).mean().detach().clamp_min(1e-3)
            loss = mse / scale
        elif mode == 'cos':
            loss = 1.0 - F.cosine_similarity(pm, tgt_f, dim=-1).mean()
        elif mode == 'vfe':
            s = pred_ls.float().clamp(-6.0, 4.0)
            loss = (0.5 * (pm - tgt_f).pow(2) * torch.exp(-2.0 * s)).mean() + s.mean()
        elif mode in ('pauli', 'pauli_low', 'pauli_high', 'pauli_dense'):
            d0 = self.w1
            trap_k, rep_w = PAULI_PARAMS[mode]
            d = torch.cdist(zf, zf)
            d = d + torch.eye(self.bs, device=self.device) * d0
            rep = F.relu(d0 - d).pow(2).mean()
            trap = zf.pow(2).mean()
            loss = mse + rep_w * rep + trap_k * trap
        elif mode == 'vfe_pauli':
            d0 = self.w1
            trap_k, rep_w = PAULI_PARAMS[mode]
            s = pred_ls.float().clamp(-6.0, 4.0)
            nll = ((0.5 * (pm - tgt_f).pow(2) * torch.exp(-2.0 * s)).mean(-1) + s.mean(-1)).mean()
            d = torch.cdist(zf, zf)
            d = d + torch.eye(self.bs, device=self.device) * d0
            rep = F.relu(d0 - d).pow(2).mean()
            loss = nll + rep_w * rep + trap_k * zf.pow(2).mean()
        elif mode == 'denoise':
            loss = mse
        elif mode == 'nce':
            from warp import predictive_infonce
            loss = mse + 3.0 * predictive_infonce(pm, tgt_f, soft=False)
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
            # decay 0 -> target never moves (frozen random target); handled via ema_d
            torch._foreach_mul_(ps_t, self.ema_d)
            torch._foreach_add_(ps_t, ps_e, alpha=1.0)  # placeholder replaced below
        return loss

    # We need EMA alpha = 1 - ema_d on GPU scalar -> write clean EMA with tensor alpha
    def _body_clean(self, mode):
        self.opt.zero_grad(set_to_none=False)
        loss = self._loss_for(mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad], 2.0, foreach=True)
        self.opt.step()
        with torch.no_grad():
            ps_e = list(self.model.enc.parameters())
            ps_t = list(self.model.tenc.parameters())
            # t = d * t + (1-d) * e  -> mul_add with tensor alpha unsupported; use two foreach ops
            torch._foreach_mul_(ps_t, self.ema_d)
            for pt, pe in zip(ps_t, ps_e):
                pt.addcmul_(pe, self.ema_one_minus_d_buf, value=1.0)
        return loss

    def _capture_all(self):
        self.hor_buf = torch.ones((), dtype=torch.long, device=self.device)
        self.ema_d = torch.full((), 0.99, device=self.device)
        self.ema_one_minus_d_buf = torch.full((), 0.01, device=self.device)
        # bind clean body
        self._body = self._body_clean

        modes = sorted(set(list(self.MODES)))
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        for mode in modes:
            self.hor_buf.fill_(1)
            self.w1.fill_(1.0 if mode != 'pauli' else 2.0)
            self.ema_d.fill_(0.99)
            self.ema_one_minus_d_buf.fill_(0.01)
            with torch.cuda.stream(s):
                for _ in range(5):
                    self._body(mode)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._body(mode)
            self.graphs[mode] = g
        torch.cuda.synchronize()

    @torch.no_grad()
    def xray_eval(self):
        """Physicist's microscope on held-out frames (55000..63000) at T=1.0 noise.
        Returns linear R2 of hidden skeleton S, decoy D, mode one-hot R2, 15-NN mode
        accuracy (random=0.125), effective rank, latent dynamical predictability."""
        self.model.eval()
        N = 4096
        pos = torch.linspace(55000, 62000, N, device=self.device).long()
        x_ev = self.world['base_x'][pos] + 1.0 * self.world['eps'][pos] + self.world['spikes'][pos]
        Z = self.model.encode(x_ev, target=False).float()
        Zc = Z - Z.mean(0, keepdim=True)

        def ridge_r2(Y):
            Y = Y.float()
            Yc = Y - Y.mean(0, keepdim=True)
            A = torch.cat([Zc, torch.ones(N, 1, device=self.device)], dim=1)
            reg = 5.0 * torch.eye(A.shape[1], device=self.device)
            reg[-1, -1] = 0.0
            Wm = torch.linalg.solve(A.T @ A + reg, A.T @ Yc)
            pred = A @ Wm
            ss_res = (Yc - pred).pow(2).sum(0)
            ss_tot = Yc.pow(2).sum(0).clamp_min(1e-6)
            return (1.0 - ss_res / ss_tot).clamp(-1.0, 1.0)

        S_y = self.world['S'][pos]
        S_std = (S_y - S_y.mean(0)) / S_y.std(0).clamp_min(1e-4)
        r2_S_all = ridge_r2(S_y)
        # oscillator j contributes 2 dims; R2 per oscillator = mean of its (x,y) R2
        r2_osc = [round(float(r2_S_all[2 * j:2 * j + 2].mean()), 3) for j in range(3)]

        D_y = self.world['D'][pos]
        r2_D = float(ridge_r2(D_y).mean())

        M_y = self.world['M'][pos]
        oh_M = F.one_hot(M_y, 8).float()
        r2_mode = float(ridge_r2(oh_M).mean())
        # linear 8-class readout accuracy (half train / half test split on eval stream)
        half = N // 2
        A_lin = torch.cat([Zc[:half], torch.ones(half, 1, device=self.device)], dim=1)
        A_te = torch.cat([Zc[half:], torch.ones(N - half, 1, device=self.device)], dim=1)
        reg_l = 5.0 * torch.eye(A_lin.shape[1], device=self.device)
        reg_l[-1, -1] = 0.0
        Wm_l = torch.linalg.solve(A_lin.T @ A_lin + reg_l, A_lin.T @ oh_M[:half])
        lin_M = float(( (A_te @ Wm_l).argmax(-1) == M_y[half:] ).float().mean())

        # 15-NN mode accuracy (euclidean in z)
        Zn = (Z - Z.mean(0)) / Z.std(0).clamp_min(1e-4)
        dist = torch.cdist(Zn, Zn)
        dist.fill_diagonal_(1e9)
        nn_idx = dist.topk(15, largest=False).indices
        nn_labels = M_y[nn_idx]
        knn_M = float((nn_labels == M_y.unsqueeze(1)).float().mean())

        # Effective rank of centered Z
        sv = torch.linalg.svdvals(Zc)
        p = (sv / sv.sum().clamp_min(1e-8))
        erank = float(torch.exp(-(p * (p.clamp_min(1e-12)).log()).sum()))

        # Latent linear predictability Z_t -> Z_{t+1}
        z_t = Z[:-1]
        z_n = Z[1:] - Z[:-1].mean(0)  # dummy unused
        Zf = Z[:-1]
        Znext = Z[1:]
        Znext_c = Znext - Znext.mean(0)
        Af = torch.cat([Zf - Zf.mean(0), torch.ones(len(Zf), 1, device=self.device)], dim=1)
        reg = 5.0 * torch.eye(Af.shape[1], device=self.device)
        reg[-1, -1] = 0.0
        Wd = torch.linalg.solve(Af.T @ Af + reg, Af.T @ Znext_c)
        dyn_r2 = float(1.0 - ((Znext_c - Af @ Wd).pow(2).sum() / Znext_c.pow(2).sum().clamp_min(1e-6)))

        # Pairwise distance CV (raw z scale) -> cluster peak signature
        sub = Z[:512]
        d = torch.cdist(sub, sub)
        vals = d[torch.triu_indices(512, 512, offset=1, device=self.device)]
        pd_cv = float(vals.std() / vals.mean().clamp_min(1e-6))

        return dict(
            R2_S=round(float(r2_S_all.mean()), 4),
            r2_osc=r2_osc,
            R2_decoy=round(r2_D, 4),
            R2_mode=round(r2_mode, 4),
            lin_M=round(lin_M, 4),
            knn_M=round(knn_M, 4),
            erank=round(erank, 2),
            dyn_R2=round(dyn_r2, 4),
            pd_cv=round(pd_cv, 4),
            z_std=round(float(Z.std(0).mean()), 4),
        )

    def run_job(self, cfg, steps=2400, seed=0):
        self.reset_state(init_seed=1000 * seed + cfg.get('init_off', 0))
        mode = cfg['mode']
        self.hor_buf.fill_(int(cfg.get('K', 1)))
        ema = float(cfg.get('ema', 0.99))
        self.ema_d.fill_(ema)
        self.ema_one_minus_d_buf.fill_(1.0 - ema)
        self.set_temp_schedule(cfg.get('temp', 'const1'), steps)

        # w1 interpretation per mode:
        # pauli* -> diameter d0; denoise -> latent noise std; others -> unused
        if 'd0' in cfg:
            w1_val = float(cfg['d0'])
        elif mode == 'denoise':
            w1_val = float(cfg.get('sd', 0.5))
        else:
            w1_val = 1.0

        self.model.train()
        t0 = time.time()
        g = self.graphs[mode]
        for step in range(steps):
            self.step_buf.fill_(step)
            self.w1.fill_(w1_val)
            g.replay()
        torch.cuda.synchronize()
        dt = time.time() - t0
        res = self.xray_eval()
        res.update(name=cfg['name'], seed=seed, mode=mode, K=cfg.get('K', 1),
                   ema=ema, temp=cfg.get('temp', 'const1'), sec=round(dt, 2))
        return res


# ---------------------------------------------------------------------------
# 4. Experimental matrix: first principles only, no labels in any loss
# ---------------------------------------------------------------------------

def all_configs():
    C = []
    def add(name, mode, **kw):
        C.append(dict(name=name, mode=mode, **kw))

    # A. 纯预测与视界/尺度/教师假设
    add('A1_bare_mse_K1', 'mse', K=1, ema=0.99)
    add('A2_bare_noema_K1', 'mse', K=1, ema=0.0)
    add('A3_bare_K16', 'mse', K=16, ema=0.99)
    add('A4_bare_K64', 'mse', K=64, ema=0.99)
    add('A5_rel_mse_K1', 'rel_mse', K=1, ema=0.99)
    add('A6_cos_dir_K1', 'cos', K=1, ema=0.99)

    # B. 去噪/吸引盆假设（弄脏现在，预测未来）
    add('B1_denoise_sd05', 'denoise', sd=0.5, K=1, ema=0.99)
    add('B2_denoise_sd2', 'denoise', sd=2.0, K=1, ema=0.99)

    # C. 变分自由能（精度加权：让噪声进高方差垃圾桶）
    add('C1_vfe_K1', 'vfe', K=1, ema=0.99)
    add('C2_vfe_noema', 'vfe', K=1, ema=0.0)
    add('C3_vfe_K16', 'vfe', K=16, ema=0.99)
    add('C4_vfe_K64', 'vfe', K=64, ema=0.99)

    # D. 泡利硬核排斥 + 箱压（零高斯形状规定，纯熵致结晶压力测试）
    add('D1_pauli_low_d1', 'pauli_low', d0=1.0)
    add('D2_pauli_mid_d2', 'pauli', d0=2.0)
    add('D3_pauli_d3', 'pauli', d0=3.0)
    add('D4_pauli_high_d4', 'pauli_high', d0=4.0)
    add('D5_pauli_high_d5_5', 'pauli_high', d0=5.5)
    add('D6_pauli_dense_d7', 'pauli_dense', d0=7.0)
    add('D7_pauli_dense_d9', 'pauli_dense', d0=9.0)
    add('D8_pauli_noema_d3', 'pauli', d0=3.0, ema=0.0)

    # E. 环境噪声温度退火 vs 淬火（不改损失几何，只改世界的冷热）
    add('E1_temp_anneal_mse', 'mse', temp='anneal')
    add('E2_temp_hot8_mse', 'mse', temp='hot')
    add('E3_temp_anneal_pauli_d3', 'pauli', d0=3.0, temp='anneal')
    add('E4_temp_quench_pauli_d3', 'pauli', d0=3.0, temp='quench')
    add('E5_temp_anneal_pauli_d6', 'pauli_high', d0=6.0, temp='anneal')

    # F. 组合第一性原理（自由能+泡利，依然零对比配对、零高斯形状）
    add('F1_vfe_pauli_d3', 'vfe_pauli', d0=3.0)
    add('F2_vfe_pauli_anneal_d3', 'vfe_pauli', d0=3.0, temp='anneal')

    # G. 对照：老冠军 InfoNCE w=3（检验对比学习会不会也被 36 倍诱饵劫持）
    add('G1_hnce_w3_ref', 'nce', K=1)
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true', help='run 1-seed short smoke test')
    ap.add_argument('--steps', type=int, default=2400)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--out', type=str, default='')
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    world = build_world('cuda')
    eng = FPEngine(world, device='cuda', dz=32, batch_size=128)
    print(f'[init] world + CUDA graphs ready in {time.time() - t_start:.1f}s', flush=True)

    cfgs = all_configs()
    steps = 800 if args.smoke else args.steps
    seeds = [0] if args.smoke else list(range(args.seeds))
    out_path = Path(args.out) if args.out else (
        OUT_DIR / ('fp_smoke.json' if args.smoke else 'fp_results.json'))

    rows = []
    if out_path.exists():
        rows = json.loads(out_path.read_text(encoding='utf-8'))
    done = {(r['name'], r['seed']) for r in rows}

    for cfg in cfgs:
        for s in seeds:
            if (cfg['name'], s) in done:
                continue
            r = eng.run_job(cfg, steps=steps, seed=s)
            rows.append(r)
            out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
            print(f"[{len(rows):02d}] {r['name']:28s} s{s} ({r['sec']}s) "
                  f"R2_S={r['R2_S']:.3f} osc={r['r2_osc']} linM={r['lin_M']:.3f} knnM={r['knn_M']:.3f} "
                  f"R2dec={r['R2_decoy']:.3f} erank={r['erank']} pdCV={r['pd_cv']}", flush=True)

    print(f'[done] {len(rows)} runs in {time.time() - t_start:.1f}s -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
