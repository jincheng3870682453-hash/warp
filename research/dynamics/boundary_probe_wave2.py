"""Wave-2 boundary probes: two new physical frontiers found from Wave-1 anomalies.

F. Sphere-locked conservative/directional dynamics:
   Unit-norm constraint on z eliminates 'balloon blow-up' (z_std -> millions seen in Wave 1),
   forcing ALL dynamics to live in DIRECTIONS on the sphere. Combined with orthogonal
   rotation predictors or plain MLP, EMA / true stop-grad / frozen targets.

G. Colored-noise swamp (Ornstein-Uhlenbeck drift):
   Real 'noise' is often smooth and locally predictable (OU drift with tau = 10/40/120),
   NOT white noise. It IS locally predictable (so 1-step JEPA should love it), yet has
   NO long-term causal structure. Sweep horizon K and ou_scale to test whether long
   horizons / multi-scale targets spontaneously REJECT colored drift as non-order.

Pure X-ray (never in loss): R2_S (skeleton), lin_M & knn_M (8 modes), R2_D (periodic decoy),
R2_OU (colored drift factors), N_leak (pure white noise), nn_cos (nearest-neighbor cosine),
erank. Half-fit / half-test out-of-sample linear readouts.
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

OUT_DIR = Path(__file__).resolve().parents[2] / 'results' / 'first_principles'
OUT_JSON = OUT_DIR / 'fp_boundary_wave2.json'


def build_ou(world, n_frames=80000, seed=777):
    rng = np.random.default_rng(seed)
    K = 6
    taus = np.array([10.0, 25.0, 40.0, 80.0, 120.0, 200.0])
    rhos = np.exp(-1.0 / taus)
    innov = np.sqrt(1.0 - rhos ** 2)
    ou = np.zeros((n_frames, K), dtype=np.float64)
    x = rng.normal(0, 1, K)
    for t in range(n_frames):
        ou[t] = x
        x = rhos * x + innov * rng.normal(0, 1, K)
    # map 6 OU factors -> 64 features -> unit-std channels -> orthonormal 128x128 mix
    W1 = rng.normal(0, 1.2, (K, 64))
    f = np.tanh(ou @ W1)
    f = f @ rng.normal(0, 1.0 / math.sqrt(64), (64, 64))
    f = (f - f.mean(0)) / (f.std(0) + 1e-6)
    pad = np.zeros((n_frames, 128), dtype=np.float64)
    pad[:, :64] = f * 0.5  # total rms per channel before final scaling ~ 0.35
    # mix with a fresh orthogonal matrix so OU overlaps channels like signal/decoy do
    Q = np.linalg.qr(rng.normal(0, 1, (128, 128)))[0]
    ou_x = pad @ Q
    # normalize so mean per-channel variance = 1.0 exactly, then ou_scale multiplies it
    ou_x = ou_x / np.sqrt(np.mean(ou_x ** 2))
    dev = world['base_x'].device
    world['ou_add'] = torch.from_numpy(ou_x).float().to(dev)
    world['ou_lat'] = torch.from_numpy(ou).float().to(dev)
    return world


class EncMLP(nn.Module):
    def __init__(self, x_dim=128, dz=32, hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(x_dim, hid), nn.SiLU(),
                                 nn.Linear(hid, hid), nn.SiLU(),
                                 nn.Linear(hid, dz))

    def forward(self, x):
        return self.net(x)


class PredMLP(nn.Module):
    def __init__(self, dz=32, hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dz, hid), nn.SiLU(), nn.Linear(hid, dz))

    def forward(self, z):
        return self.net(z)


def orth_from_w(W, iters=5):
    X = W / (W.norm() * math.sqrt(W.shape[0]) + 1e-6) * 2.0
    for _ in range(iters):
        X = 1.5 * X - 0.5 * (X @ X.T) @ X
    return X


class W2Group:
    def __init__(self, world, pred_kind='mlp', target_mode='ema', loss_kind='mse', sphere=False,
                 batch_size=128, lr=1.5e-3, device='cuda'):
        self.device = torch.device(device)
        self.world = world
        self.pred_kind = pred_kind
        self.target_mode = target_mode
        self.loss_kind = loss_kind
        self.sphere = sphere
        self.bs = batch_size

        torch.manual_seed(777)
        self.enc = EncMLP().to(self.device)
        self.tenc = EncMLP().to(self.device)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        self.pred_mlp = PredMLP().to(self.device)
        self.pred_lin = nn.Linear(32, 32, bias=False).to(self.device)

        if pred_kind == 'mlp':
            params = list(self.enc.parameters()) + list(self.pred_mlp.parameters())
        else:
            params = list(self.enc.parameters()) + list(self.pred_lin.parameters())
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4, capturable=True, foreach=True)

        self.hor_buf = torch.ones((), dtype=torch.long, device=self.device)
        self.ou_buf = torch.zeros((), device=self.device)
        self.ema_d = torch.full((), 0.99, device=self.device)
        self.ema_one_minus = torch.full((), 0.01, device=self.device)
        self.step_buf = torch.zeros((), dtype=torch.long, device=self.device)
        self.arange_bs = torch.arange(batch_size, device=self.device)
        self.perm_idx = torch.randperm(41000, device=self.device) + 2000

        self._capture()

    def enc_z(self, x, target=False):
        net = self.tenc if target else self.enc
        z = net(x)
        if self.sphere:
            z = F.normalize(z, dim=-1)
        return z

    def pred_fn(self, z):
        if self.pred_kind == 'mlp':
            out = self.pred_mlp(z)
        else:
            out = z @ orth_from_w(self.pred_lin.weight).T
        if self.sphere and self.loss_kind == 'cos':
            out = F.normalize(out, dim=-1)
        return out

    def body(self):
        w = self.world
        self.opt.zero_grad(set_to_none=False)
        raw_pos = (self.step_buf * self.bs + self.arange_bs) % 40000
        idx = self.perm_idx[raw_pos]
        tpos = idx + self.hor_buf
        x0 = w['base_x'][idx] + self.ou_buf * w['ou_add'][idx] + w['eps'][idx] + w['spikes'][idx]
        xt = w['base_x'][tpos] + self.ou_buf * w['ou_add'][tpos] + w['eps'][tpos] + w['spikes'][tpos]
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z = self.enc_z(x0, target=False)
            tgt = self.enc_z(xt, target=True) if self.target_mode != 'sg' else self.enc_z(xt, target=False)
            out = self.pred_fn(z)
        tf = tgt.float().detach()
        of = out.float()
        if self.loss_kind == 'cos':
            loss = (1.0 - F.cosine_similarity(of, tf, dim=-1)).mean()
        else:
            loss = F.mse_loss(of, tf)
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
        enc_new = EncMLP().to(self.device)
        self.enc.load_state_dict(enc_new.state_dict())
        if self.target_mode == 'fro':
            torch.manual_seed(4242)
            t_new = EncMLP().to(self.device)
            self.tenc.load_state_dict(t_new.state_dict())
        else:
            self.tenc.load_state_dict(self.enc.state_dict())
        torch.manual_seed(seed + 500)
        for m in (self.pred_mlp, self.pred_lin):
            for mm in m.modules():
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

    def run_job(self, cfg, steps, seed):
        t0 = time.time()
        self.reset_state(seed=seed * 1000 + 23, hor=cfg['hor'], ema=cfg['ema'], ou_scale=cfg['ou_scale'])
        self.enc.train()
        rng = np.random.default_rng(seed * 999 + 5)
        for step in range(steps):
            if cfg['multih']:
                self.hor_buf.fill_(int(rng.choice([1, 4, 16, 64])))
            self.step_buf.fill_(step)
            self.g.replay()
        torch.cuda.synchronize()
        res = xray_eval_w2(self.enc, self.world, self.sphere, cfg['ou_scale'])
        res.update(dict(name=cfg['name'], seed=seed, sec=round(time.time() - t0, 2)))
        return res


@torch.no_grad()
def xray_eval_w2(enc, world, sphere, ou_scale):
    enc.eval()
    dev = world['base_x'].device
    N = 4096
    pos = torch.linspace(55000, 62000, N, device=dev).long()
    x_ev = world['base_x'][pos] + ou_scale * world['ou_add'][pos] + world['eps'][pos] + world['spikes'][pos]
    Z = enc(x_ev).float()
    if sphere:
        Z = F.normalize(Z, dim=-1)
    Zc = Z - Z.mean(0, keepdim=True)

    g = torch.Generator().manual_seed(12345)
    Qn, _ = torch.linalg.qr(torch.randn(128, 8, generator=g).to(dev))
    Yn = world['eps'][pos] @ Qn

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

    r2_S = float(out_r2(world['S'][pos]).mean())
    r2_D = float(out_r2(world['D'][pos]).mean())
    r2_ou = float(out_r2(world['ou_lat'][pos]).mean()) if ou_scale > 0 else 0.0
    r2_n = float(out_r2(Yn).mean())

    M_y = world['M'][pos]
    oh_M = F.one_hot(M_y, 8).float()
    Wm = torch.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ oh_M[:half])
    lin_M = float(((A_te @ Wm).argmax(-1) == M_y[half:]).float().mean())

    Zn = F.normalize(Z, dim=-1)
    sim = Zn @ Zn.T
    sim.fill_diagonal_(-1.0)
    nn_cos = float(sim.max(dim=1).values.mean())
    dist = torch.cdist(Zn, Zn)
    dist.fill_diagonal_(1e9)
    nn_idx = dist.topk(15, largest=False).indices
    nn_labels = M_y[nn_idx]
    knn_M = float((nn_labels == M_y[:, None]).float().mean())

    sv = torch.linalg.svdvals(Zc)
    p = sv / sv.sum().clamp_min(1e-8)
    erank = float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))
    z_std = float(Z.std(0).mean())
    return dict(R2_S=round(r2_S, 4), lin_M=round(lin_M, 4), knn_M=round(knn_M, 4),
                R2_D=round(r2_D, 4), R2_OU=round(r2_ou, 4), N_leak=round(r2_n, 4),
                nn_cos=round(nn_cos, 3), erank=round(erank, 2), z_std=round(z_std, 4))


def make_configs():
    cfgs = []

    def add(name, family, pred_kind='mlp', target_mode='ema', loss_kind='mse', sphere=False,
            hor=8, ema=0.99, ou_scale=0.0, multih=False):
        cfgs.append(dict(name=name, family=family, pred_kind=pred_kind, target_mode=target_mode,
                         loss_kind=loss_kind, sphere=sphere, hor=hor, ema=ema,
                         ou_scale=ou_scale, multih=multih))

    # F. Sphere-locked directional dynamics (norm pinned to 1, no blow-up allowed)
    add('F1_sph_orth_ema_k1', 'F_sphere', 'orth', 'ema', 'mse', True, hor=1, ema=0.99)
    add('F2_sph_orth_ema_k8', 'F_sphere', 'orth', 'ema', 'mse', True, hor=8, ema=0.99)
    add('F3_sph_orth_sg_k1', 'F_sphere', 'orth', 'sg', 'mse', True, hor=1)
    add('F4_sph_orth_sg_k8', 'F_sphere', 'orth', 'sg', 'mse', True, hor=8)
    add('F5_sph_mlp_ema_k8', 'F_sphere', 'mlp', 'ema', 'mse', True, hor=8, ema=0.99)
    add('F6_sph_mlp_sg_k8', 'F_sphere', 'mlp', 'sg', 'mse', True, hor=8)
    add('F7_sph_mlp_sg_k32', 'F_sphere', 'mlp', 'sg', 'mse', True, hor=32)
    add('F8_sph_mlp_fro_cos_k8', 'F_sphere', 'mlp', 'fro', 'cos', True, hor=8)

    # G. Colored-noise swamp (OU smooth random drift, locally predictable, zero long-term law)
    add('G1_ou3_ema_k1', 'G_colored', 'mlp', 'ema', 'mse', hor=1, ema=0.99, ou_scale=3.0)
    add('G2_ou3_ema_k8', 'G_colored', 'mlp', 'ema', 'mse', hor=8, ema=0.99, ou_scale=3.0)
    add('G3_ou3_ema_k32', 'G_colored', 'mlp', 'ema', 'mse', hor=32, ema=0.99, ou_scale=3.0)
    add('G4_ou3_ema_k64', 'G_colored', 'mlp', 'ema', 'mse', hor=64, ema=0.99, ou_scale=3.0)
    add('G5_ou3_sg_k8', 'G_colored', 'mlp', 'sg', 'mse', hor=8, ou_scale=3.0)
    add('G6_ou3_fro_mse_k8', 'G_colored', 'mlp', 'fro', 'mse', hor=8, ou_scale=3.0)
    add('G7_ou3_fro_cos_k8', 'G_colored', 'mlp', 'fro', 'cos', hor=8, ou_scale=3.0)
    add('G8_ou3_ms_ema', 'G_colored', 'mlp', 'ema', 'mse', multih=True, ema=0.99, ou_scale=3.0)
    add('G9_ou3_sph_ema_k16', 'G_colored', 'mlp', 'ema', 'mse', sphere=True, hor=16, ema=0.99, ou_scale=3.0)
    add('G10_ou3_sph_orth_k16', 'G_colored', 'orth', 'ema', 'mse', sphere=True, hor=16, ema=0.99, ou_scale=3.0)

    # H. Extreme loud colored drift (6x variance of signal)
    add('H1_ou6_ema_k1', 'H_loudOU', 'mlp', 'ema', 'mse', hor=1, ema=0.99, ou_scale=6.0)
    add('H2_ou6_ema_k32', 'H_loudOU', 'mlp', 'ema', 'mse', hor=32, ema=0.99, ou_scale=6.0)
    add('H3_ou6_ms_ema', 'H_loudOU', 'mlp', 'ema', 'mse', multih=True, ema=0.99, ou_scale=6.0)
    add('H4_ou6_fro_cos_k8', 'H_loudOU', 'mlp', 'fro', 'cos', hor=8, ou_scale=6.0)
    add('H5_ou6_sph_ema_k32', 'H_loudOU', 'mlp', 'ema', 'mse', sphere=True, hor=32, ema=0.99, ou_scale=6.0)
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

    world = build_ou(build_world('cuda'))
    cfgs = make_configs()
    if args.smoke:
        cfgs = [cfgs[0], cfgs[2], cfgs[5], cfgs[7], cfgs[8], cfgs[9], cfgs[11], cfgs[16], cfgs[18], cfgs[22]]
        steps, seeds = 300, 1
    else:
        steps, seeds = args.steps, args.seeds

    groups = {}
    for c in cfgs:
        key = (c['pred_kind'], c['target_mode'], c['loss_kind'], c['sphere'])
        groups.setdefault(key, []).append(c)
    print(f'{len(cfgs)} configs in {len(groups)} graph groups', flush=True)

    rows = []
    if OUT_JSON.exists() and not args.smoke:
        rows = json.loads(OUT_JSON.read_text(encoding='utf-8'))
    done = {(r['name'], r['seed']) for r in rows}

    for key, gc in groups.items():
        t0 = time.time()
        grp = W2Group(world, pred_kind=gc[0]['pred_kind'], target_mode=gc[0]['target_mode'],
                      loss_kind=gc[0]['loss_kind'], sphere=gc[0]['sphere'])
        print(f'captured {key} in {time.time() - t0:.2f}s', flush=True)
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
                print(f"{c['name']:22s} s{s} ({r['sec']}s) S={r['R2_S']:.3f} linM={r['lin_M']:.3f} "
                      f"knnM={r['knn_M']:.3f} D={r['R2_D']:.3f} OU={r['R2_OU']:.3f} "
                      f"nnCos={r['nn_cos']:.3f} er={r['erank']} zstd={r['z_std']}", flush=True)


if __name__ == '__main__':
    main()
