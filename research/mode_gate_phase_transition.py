"""First-principles test of the Double-Gate Law for discrete state nucleation in pure-prediction JEPA.

Pure latent MSE prediction + EMA target. ZERO labels, ZERO contrastive pairs, ZERO repulsion, ZERO variance weights.
Only physical coupling of hidden mode M to single-frame observation (Gate 1) is swept; Markov persistence (Gate 2) is held fixed.
Second arm: hold M coupling at frequency-only (beta=0) and vary Gate 2 persistence.
Third arm: multi-frame spaced context (lagged frames) to open Gate 1 perceptually.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / 'research') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'research'))
from action_physics_v2 import EncMLP

OUT_DIR = Path(os.environ.get('JEPA_RESULTS_DIR', str(REPO_ROOT / 'results' / 'first_principles')))
OUT_JSON = OUT_DIR / 'fp_mode_gate_transition.json'


_BASE_TRAJ_CACHE = {}


def build_gate_world(device='cuda', beta=0.0, stay_prob=None, seed=4242, n_frames=80000):
    cache_dir = Path(os.environ.get('JEPA_CACHE_DIR', str(REPO_ROOT / '.cache')))
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f'gate_world_b{beta}_p{stay_prob}_s{seed}.pt'
    if cache.exists():
        cached = torch.load(cache, map_location=device, weights_only=False)
        if 'base_x_nodecoy' in cached:
            return cached

    tkey = (stay_prob, seed, n_frames)
    if tkey in _BASE_TRAJ_CACHE:
        X_arr, V_arr, M_arr, D, mode_bias, mode_sig = _BASE_TRAJ_CACHE[tkey]
        # skip trajectory simulation, jump straight to observation construction with fresh projection rng
        rng = np.random.default_rng(seed + 8888)
        oh = np.eye(8)[M_arr]
        h_vec = np.concatenate([np.sin(X_arr), np.cos(X_arr), V_arr, beta * oh @ mode_sig], axis=1)
        U = np.tanh(h_vec @ rng.normal(0, 1.0 / math.sqrt(h_vec.shape[1]), (h_vec.shape[1], 64)) + rng.normal(0, 0.4, 64))
        U = U @ rng.normal(0, 1.0 / math.sqrt(64), (64, 64))
        U = (U - U.mean(0)) / (U.std(0) + 1e-6)
        Dfeat = np.tanh(D @ rng.normal(0, 1.5, (4, 64)) + rng.normal(0, 0.3, 64))
        Dfeat = Dfeat @ rng.normal(0, 1.0 / math.sqrt(64), (64, 64))
        Dfeat = (Dfeat - Dfeat.mean(0)) / (Dfeat.std(0) + 1e-6) * 6.0
        Q_obs = np.linalg.qr(rng.normal(0, 1, (128, 128)))[0]
        base_x = torch.from_numpy(np.concatenate([U, Dfeat], axis=1) @ Q_obs).float().to(device)
        base_x_nodecoy = torch.from_numpy(np.concatenate([U, np.zeros_like(Dfeat)], axis=1) @ Q_obs).float().to(device)
        eps = torch.from_numpy(rng.normal(0, 1.0, (n_frames, 128))).float().to(device)
        spikes = torch.from_numpy((rng.random(n_frames) < 0.02)[:, None] * rng.standard_t(2.0, (n_frames, 128))).float().to(device)
        dev = torch.device(device)
        w = dict(base_x=base_x, base_x_nodecoy=base_x_nodecoy, eps=eps, spikes=spikes,
                 M=torch.from_numpy(M_arr).long().to(dev), D=torch.from_numpy(D).float().to(dev),
                 X=torch.from_numpy(X_arr).float().to(dev), V=torch.from_numpy(V_arr).float().to(dev))
        torch.save(w, cache)
        return w

    rng = np.random.default_rng(seed)
    n_modes = 8
    K_mode = n_modes
    Tmat = np.full((K_mode, K_mode), 0.012 / (K_mode - 1))
    Tmat[0, 1] = Tmat[2, 3] = Tmat[4, 5] = 0.006
    Tmat[1, 2] = Tmat[5, 6] = 0.006
    if stay_prob is not None:
        off_scale = (1.0 - stay_prob)
        off_mat = Tmat.copy()
        np.fill_diagonal(off_mat, 0.0)
        row_sum = off_mat.sum(1, keepdims=True)
        Tmat = off_mat / row_sum * off_scale
        np.fill_diagonal(Tmat, stay_prob)
    else:
        for k in range(K_mode):
            Tmat[k, k] = 1.0 - Tmat[k].sum()
    mode_bias = np.linspace(-0.42, 0.42, n_modes) + rng.normal(0, 0.03, n_modes)
    mode_sig = rng.normal(0, 1.0, (n_modes, 8))
    mode_sig = mode_sig / np.linalg.norm(mode_sig, axis=1, keepdims=True) * 2.0

    x = rng.uniform(-math.pi, math.pi, 3).astype(np.float64)
    v = rng.normal(0, 0.4, 3).astype(np.float64)
    g0 = np.array([1.0, 0.72, 0.50], dtype=np.float64)
    gamma, cpl = 0.06, 0.55
    dt_sub = 0.1

    M_arr = np.zeros(n_frames, dtype=np.int64)
    X_arr = np.zeros((n_frames, 3))
    V_arr = np.zeros((n_frames, 3))
    m = 3

    def accel(xx, vv, mm):
        om2 = g0 * (1.0 + mode_bias[mm])
        a0 = -om2 * np.sin(xx) - gamma * vv
        for j in range(3):
            a0[j] += cpl * (np.sin(xx[(j + 1) % 3] - xx[j]) + np.sin(xx[(j - 1) % 3] - xx[j]))
        return a0

    for t in range(n_frames):
        M_arr[t] = m; X_arr[t] = x; V_arr[t] = v
        for _ in range(10):
            k1x = v; k1v = accel(x, v, m)
            k2x = v + 0.5 * dt_sub * k1v; k2v = accel(x + 0.5 * dt_sub * k1x, v + 0.5 * dt_sub * k1v, m)
            k3x = v + 0.5 * dt_sub * k2v; k3v = accel(x + 0.5 * dt_sub * k2x, v + 0.5 * dt_sub * k2v, m)
            k4x = v + dt_sub * k3v; k4v = accel(x + dt_sub * k3x, v + dt_sub * k3v, m)
            x = x + (dt_sub / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
            v = v + (dt_sub / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        v = v + rng.normal(0, 0.015, 3)
        if rng.random() < (1.0 - Tmat[m, m]):
            probs = Tmat[m].copy(); probs[m] = 0.0; probs /= probs.sum()
            m = int(rng.choice(K_mode, p=probs))

    # Loud smooth decoy (36x variance), independent of M
    D = np.zeros((n_frames, 4))
    pd_ = np.array([1.0, 0.2, 0.5, 1.2])
    wd = np.array([0.55, 0.27])
    for t in range(n_frames):
        D[t] = pd_
        for _ in range(5):
            for j in range(2):
                xx, yy = pd_[2 * j], pd_[2 * j + 1]
                r2 = xx * xx + yy * yy
                pd_[2 * j] = xx + 0.2 * ((1.0 - r2) * xx - wd[j] * yy) + rng.normal(0, 0.004)
                pd_[2 * j + 1] = yy + 0.2 * (wd[j] * xx + (1.0 - r2) * yy) + rng.normal(0, 0.004)

    _BASE_TRAJ_CACHE[tkey] = (X_arr, V_arr, M_arr, D, mode_bias, mode_sig)
    oh = np.eye(n_modes)[M_arr]
    # Signal features: position sin/cos, velocity, plus beta * mode signature
    h_vec = np.concatenate([np.sin(X_arr), np.cos(X_arr), V_arr, beta * oh @ mode_sig], axis=1)
    U = np.tanh(h_vec @ rng.normal(0, 1.0 / math.sqrt(h_vec.shape[1]), (h_vec.shape[1], 64)) + rng.normal(0, 0.4, 64))
    U = U @ rng.normal(0, 1.0 / math.sqrt(64), (64, 64))
    U = (U - U.mean(0)) / (U.std(0) + 1e-6)

    Dfeat = np.tanh(D @ rng.normal(0, 1.5, (4, 64)) + rng.normal(0, 0.3, 64))
    Dfeat = Dfeat @ rng.normal(0, 1.0 / math.sqrt(64), (64, 64))
    Dfeat = (Dfeat - Dfeat.mean(0)) / (Dfeat.std(0) + 1e-6) * 6.0

    Q_obs = np.linalg.qr(rng.normal(0, 1, (128, 128)))[0]
    base_x = torch.from_numpy(np.concatenate([U, Dfeat], axis=1) @ Q_obs).float().to(device)
    base_x_nodecoy = torch.from_numpy(np.concatenate([U, np.zeros_like(Dfeat)], axis=1) @ Q_obs).float().to(device)
    eps = torch.from_numpy(rng.normal(0, 1.0, (n_frames, 128))).float().to(device)
    spikes = torch.from_numpy((rng.random(n_frames) < 0.02)[:, None] * rng.standard_t(2.0, (n_frames, 128))).float().to(device)

    dev = torch.device(device)
    w = dict(base_x=base_x, base_x_nodecoy=base_x_nodecoy, eps=eps, spikes=spikes,
             M=torch.from_numpy(M_arr).long().to(dev),
             D=torch.from_numpy(D).float().to(dev),
             X=torch.from_numpy(X_arr).float().to(dev),
             V=torch.from_numpy(V_arr).float().to(dev))
    torch.save(w, cache)
    return w


def gate1_accuracy(w):
    """Linear ridge classification accuracy of M from a single raw frame x_t (held-out half)."""
    N = 4096
    pos = torch.linspace(55000, 62000, N, device='cuda').long()
    half = N // 2
    X = (w['base_x'][pos] + w['eps'][pos] + w['spikes'][pos])
    Y = F.one_hot(w['M'][pos], 8).float()
    mu, sd = X[:half].mean(0), X[:half].std(0) + 1e-5
    Xs = (X - mu) / sd
    A = torch.cat([Xs[:half], torch.ones(half, 1, device='cuda')], 1)
    B = torch.cat([Xs[half:], torch.ones(N - half, 1, device='cuda')], 1)
    reg = torch.eye(129, device='cuda') * 1.0; reg[-1, -1] = 0
    Wm = torch.linalg.solve(A.T @ A + reg, A.T @ (Y[:half] - Y[:half].mean(0)))
    return float(((B @ Wm).argmax(-1) == w['M'][pos[half:]]).float().mean())


class PureJEPA:
    """Pure single-frame (or lagged multi-frame) prediction JEPA: MSE in latent space, EMA target."""
    def __init__(self, world, ctx=1, lag=4, hor=4, ema=0.99, target_mode='ema', device='cuda'):
        self.device = torch.device(device)
        self.world = world
        self.ctx = ctx
        self.lag = lag
        self.hor = hor
        self.ema_val = ema
        self.target_mode = target_mode
        self.bs = 128
        in_dim = 128 * ctx
        torch.manual_seed(777)
        self.enc = EncMLP(x_dim=in_dim).to(self.device)
        self.tenc = EncMLP(x_dim=in_dim).to(self.device)
        for p in self.tenc.parameters():
            p.requires_grad_(False)
        self.pred = nn.Sequential(nn.Linear(32, 256), nn.SiLU(), nn.Linear(256, 32)).to(self.device)
        self.opt = torch.optim.AdamW(list(self.enc.parameters()) + list(self.pred.parameters()),
                                     lr=1.5e-3, weight_decay=1e-4, capturable=True, foreach=True)
        self.step_buf = torch.zeros((), dtype=torch.long, device=self.device)
        self.ema_d = torch.full((), ema, device=self.device)
        self.ema_om = torch.full((), 1 - ema, device=self.device)
        self.arange_bs = torch.arange(self.bs, device=self.device)
        self.perm_idx = torch.randperm(39000, device=self.device) + 2000 + lag * max(0, ctx - 1)
        self.ctx_offsets = -torch.arange(ctx, device=self.device) * lag  # 0, -lag, -2*lag...
        self._capture()

    def frame(self, t_idx):
        w = self.world
        return w['base_x'][t_idx] + w['eps'][t_idx] + w['spikes'][t_idx]

    def get_obs(self, idx):
        parts = [self.frame(idx + off) for off in self.ctx_offsets]
        return torch.cat(parts, dim=-1)

    def body(self):
        self.opt.zero_grad(set_to_none=False)
        raw_pos = (self.step_buf * self.bs + self.arange_bs) % 38000
        idx = self.perm_idx[raw_pos]
        x0 = self.get_obs(idx)
        # target observes the SAME relative frame stack shifted by horizon hor (target-side context!)
        xt = self.get_obs(idx + self.hor)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            z = self.enc(x0)
            tgt = self.tenc(xt)
            out = self.pred(z)
        loss = F.mse_loss(out.float(), tgt.float().detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.opt.param_groups[0]['params']), 2.0, foreach=True)
        self.opt.step()
        with torch.no_grad():
            for pt, pe in zip(self.tenc.parameters(), self.enc.parameters()):
                pt.mul_(self.ema_d).addcmul_(pe, self.ema_om, value=1.0)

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

    def run_job(self, steps, seed):
        t0 = time.time()
        torch.manual_seed(seed * 1000 + 31)
        self.enc.load_state_dict(EncMLP(x_dim=128 * self.ctx).to(self.device).state_dict())
        self.tenc.load_state_dict(self.enc.state_dict())
        torch.manual_seed(seed * 1000 + 531)
        for m in self.pred.modules():
            if isinstance(m, nn.Linear):
                m.reset_parameters()
        for st in self.opt.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    v.zero_()
        self.enc.train(); self.pred.train()
        for s in range(steps):
            self.step_buf.fill_(s)
            self.g.replay()
        torch.cuda.synchronize()
        return self.xray(steps, seed, time.time() - t0)

    @torch.no_grad()
    def xray(self, steps, seed, sec):
        self.enc.eval()
        w = self.world
        N = 4096
        pos = torch.linspace(55000, 62000, N, device='cuda').long()
        Z = self.enc(self.get_obs(pos)).float()
        Zc = Z - Z.mean(0, keepdim=True)
        half = N // 2
        A = torch.cat([Zc[:half], torch.ones(half, 1, device='cuda')], 1)
        B = torch.cat([Zc[half:], torch.ones(N - half, 1, device='cuda')], 1)
        reg = torch.eye(33, device='cuda') * 5.0; reg[-1, -1] = 0.0
        M_y = w['M'][pos]
        oh = F.one_hot(M_y, 8).float()
        Wm = torch.linalg.solve(A.T @ A + reg, A.T @ (oh[:half] - oh[:half].mean(0)))
        pm = (B @ Wm).argmax(-1)
        lin_M = float((pm == M_y[half:]).float().mean())
        recalls = [round(float((pm[M_y[half:] == m] == m).float().mean()), 2) for m in range(8)]
        n_carved = sum(1 for r in recalls if r > 0.45)

        def r2(Y):
            ym = Y[:half].mean(0)
            W = torch.linalg.solve(A.T @ A + reg, A.T @ (Y[:half] - ym))
            p = B @ W + ym
            return round(float((1 - (Y[half:] - p).pow(2).mean(0) / Y[half:].var(0).clamp_min(1e-8)).clamp(-1, 1).mean()), 4)

        r2_sin = r2(torch.sin(w['X'][pos]))
        r2_cos = r2(torch.cos(w['X'][pos]))
        r2_vel = r2(w['V'][pos])
        r2_D = r2(w['D'][pos])
        sv = torch.linalg.svdvals(Zc)
        p_sv = sv / sv.sum().clamp_min(1e-8)
        erank = round(float(torch.exp(-(p_sv * torch.log(p_sv + 1e-12)).sum())), 2)
        km_ari = round(adjusted_rand_score(M_y.cpu().numpy(),
                      KMeans(n_clusters=8, n_init=4, random_state=0).fit_predict(Zc.cpu().numpy())), 3)
        return dict(name=self.name, seed=seed, steps=steps, lin_M=round(lin_M, 4), n_carved=n_carved,
                    recalls=recalls, km_ari=km_ari, sinX=r2_sin, cosX=r2_cos, vel=r2_vel,
                    R2_D=r2_D, erank=erank, sec=round(sec, 2))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    jobs = []
    # Arm 1: sweep Gate 1 (observation coupling beta) with fixed Gate 2 (Markov chain)
    betas = [0.0, 0.004, 0.008, 0.012, 0.02, 0.035, 0.07]
    if args.smoke:
        betas = [0.0, 1.5, 4.0]
    for beta in betas:
        jobs.append(dict(arm='gate1_beta', tag=f'beta_{beta}', beta=beta, stay_prob=None, ctx=1, lag=4, hor=4))

    # Arm 2: sweep Gate 2 (persistence) with Gate 1 CLOSED (beta=0)
    if not args.smoke:
        for sp in [0.995, 0.97, 0.85]:
            jobs.append(dict(arm='gate2_stay', tag=f'stay_{sp}', beta=0.0, stay_prob=sp, ctx=1, lag=4, hor=4))
        # Arm 3: open Gate 1 via lagged multi-frame context (beta=0, context sees rotation over lag*steps)
        for ctx, lag in [(4, 4), (8, 4), (8, 12)]:
            jobs.append(dict(arm='context', tag=f'ctx{ctx}_lag{lag}', beta=0.0, stay_prob=None, ctx=ctx, lag=lag, hor=4))
        # Cross-check: beta moderate + context
        jobs.append(dict(arm='cross', tag='beta0.4_ctx4_lag4', beta=0.4, stay_prob=None, ctx=4, lag=4, hor=4))

    seeds = [0] if args.smoke else [0, 1, 2, 3]
    steps = 300 if args.smoke else 4000

    rows = []
    if OUT_JSON.exists() and not args.smoke:
        rows = json.loads(OUT_JSON.read_text(encoding='utf-8'))
    done = {(r['name'], r['seed']) for r in rows}

    for j in jobs:
        w = build_gate_world('cuda', beta=j['beta'], stay_prob=j['stay_prob'])
        g1 = gate1_accuracy(w)
        name = f"{j['arm'][:5]}_{j['tag']}"
        print(f"--- {name}: G1 single-frame mode acc = {g1:.4f} (chance 0.125) ---", flush=True)
        # group by ctx/lag
        pure = PureJEPA(w, ctx=j['ctx'], lag=j['lag'], hor=j['hor'], ema=0.99)
        pure.name = name
        for s in seeds:
            if (name, s) in done:
                continue
            r = pure.run_job(steps, s)
            r.update(dict(arm=j['arm'], G1=g1, beta=j['beta']))
            rows.append(r)
            done.add((name, s))
            if not args.smoke:
                tmp = OUT_JSON.with_suffix('.tmp')
                tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
                tmp.replace(OUT_JSON)
            print(f"{name:28s} s{s} ({r['sec']}s) G1={g1:.3f} -> linM={r['lin_M']:.3f} carved={r['n_carved']} "
                  f"ARI={r['km_ari']:.3f} sinX={r['sinX']:.3f} cosX={r['cosX']:.3f} vel={r['vel']:.3f} "
                  f"D={r['R2_D']:.3f} er={r['erank']} rec={r['recalls']}", flush=True)


if __name__ == '__main__':
    main()
