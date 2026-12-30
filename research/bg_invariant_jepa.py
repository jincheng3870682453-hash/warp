"""Background-invariant JEPA experiment.

The only training signal is future-embedding MSE. Context and target can share
physical state while using independent nuisance backgrounds. This tests whether
JEPA can learn state instead of a predictable texture shortcut.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from mjepa.core import MJEPA
from mjepa.train import DEV
from mjepa.transfer import center
from mjepa.world import World

HORIZONS = (1, 4, 8)
BATCH = 32
STEPS = 600
MU = 0.05
BG = 0.25
FRESH = 0.05


def normalized_prediction_loss(m, state, act, hh, target, stu):
    pred = m.predict(state, act, hh)
    scale = target.detach().std(0).clamp_min(0.05)
    mse = ((pred - target.detach()) / scale).square().mean()
    var = torch.relu(0.1 - stu.std(0)).mean()
    return mse + 0.1 * var

def _independent_worlds(seed, batch, mode):
    a = World(mu=MU, seed=seed, bg_persist=BG, bg_fresh=FRESH, vscale=1).reset(batch)
    b = a.clone()
    b.bg = np.random.default_rng(seed + 1000003).normal(size=a.bg.shape).astype(np.float32)
    b.bg = (b.bg - b.bg.mean(axis=(1, 2), keepdims=True)) / b.bg.std(axis=(1, 2), keepdims=True)
    b.rng = np.random.default_rng(seed + 2000003)
    if mode == 'denoise':
        b.bg[:] = 0
        b.bg_fresh = 0
    return a, b


def batch_traj(seed, length, batch=BATCH, mode='same'):
    a, b = _independent_worlds(seed, batch, mode)
    oa, ob, acts = [a.render()], [b.render()], []
    for _ in range(length):
        act = a.rng.integers(0, 5, batch)
        acts.append(act)
        a.step(act)
        b.step(act)
        oa.append(a.render())
        ob.append(b.render())
    oa, ob = torch.stack(oa, 1), torch.stack(ob, 1)
    if mode == 'same':
        ob = oa.clone()
    elif mode not in ('cross', 'cross_sym', 'cross_inv', 'cross_norm', 'denoise'):
        raise ValueError(mode)
    return oa.to(DEV), ob.to(DEV), torch.from_numpy(np.stack(acts, 1)).to(DEV)


def train(seed, mode, steps=STEPS):
    torch.manual_seed(seed)
    m = MJEPA(n_hor=len(HORIZONS)).to(DEV)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1.5e-3, weight_decay=1e-4)
    for step in range(steps):
        oa, ob, act = batch_traj(700000 + 10000 * seed + step, max(HORIZONS) + 4, mode=mode)
        n, L = oa.shape[0], oa.shape[1] - 1
        za = m.encode(oa.reshape(-1, 1, 64, 64)).reshape(n, L + 1, -1)
        if mode in ('cross_sym', 'cross_inv', 'cross_norm'):
            zb = m.encode(ob.reshape(-1, 1, 64, 64)).reshape(n, L + 1, -1)
            ta = m.target_encode(oa.reshape(-1, 1, 64, 64)).reshape(n, L + 1, -1)
        else:
            zb, ta = None, None
        tb = m.target_encode(ob.reshape(-1, 1, 64, 64)).reshape(n, L + 1, -1)
        s = m.advance(za[:, 0], za[:, 0])
        sb = m.advance(zb[:, 0], zb[:, 0]) if zb is not None else None
        loss, cnt = 0., 0
        for t in range(L - max(HORIZONS) + 1):
            for hi, h in enumerate(HORIZONS):
                hh = torch.full((n,), hi, dtype=torch.long, device=DEV)
                loss = loss + (normalized_prediction_loss(m, s, act[:, t], hh, tb[:, t + h], za[:, t + h])
                               if mode == 'cross_norm' else m.loss(s, act[:, t], hh, tb[:, t + h], za[:, t + h]))
                if zb is not None:
                    loss = loss + (normalized_prediction_loss(m, sb, act[:, t], hh, ta[:, t + h], zb[:, t + h])
                                   if mode == 'cross_norm' else m.loss(sb, act[:, t], hh, ta[:, t + h], zb[:, t + h]))
                    if mode == 'cross_inv':
                        loss = loss + 0.2 * (za[:, t] - zb[:, t]).square().mean()
                cnt += 1
            s = m.advance(s, za[:, t + 1])
            if sb is not None:
                sb = m.advance(sb, zb[:, t + 1])
        loss = loss / (cnt * (2 if zb is not None else 1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.)
        opt.step()
        m.ema_update(.99)
        if (step + 1) % 300 == 0 or step + 1 == steps:
            print(f'{mode} seed={seed} step={step+1} loss={float(loss):.5f} zstd={float(za.std()):.3f}', flush=True)
    return m.eval()


@torch.no_grad()
def readout(m, bg, seed, n=512):
    tr, te, ys_tr, ys_te = [], [], [], []
    for i in range(n // 256):
        for target, ys, s in ((tr, ys_tr, seed + i), (te, ys_te, seed + 10000 + i)):
            w = World(mu=MU, seed=s, bg_persist=bg, bg_fresh=0, vscale=1).reset(256)
            target.append(m.encode(w.render().to(DEV)))
            ys.append(center(w))
    tr, te = torch.cat(tr), torch.cat(te)
    ys_tr, ys_te = torch.cat(ys_tr), torch.cat(ys_te)
    # independent static ridge probe in each background condition
    x = (tr - tr.mean(0)) / tr.std(0).clamp_min(1e-3)
    y = (ys_tr - ys_tr.mean(0)) / ys_tr.std(0).clamp_min(1e-3)
    reg = 1e-2
    w = torch.linalg.solve(x.T @ x + reg * torch.eye(x.shape[1], device=DEV), x.T @ y)
    xt = (te - tr.mean(0)) / tr.std(0).clamp_min(1e-3)
    pred = xt @ w * ys_tr.std(0) + ys_tr.mean(0)
    return float((pred - ys_te).square().mean().sqrt())


@torch.no_grad()
def one_step(m, mode, seed, n=512):
    oa, ob, act = batch_traj(seed, max(HORIZONS) + 4, batch=n, mode=mode)
    za = m.encode(oa[:, :3].reshape(-1, 1, 64, 64)).reshape(n, 3, -1)
    zt = m.target_encode(ob[:, 4].reshape(-1, 1, 64, 64))
    s = m.observe(list(za.unbind(1)), 'signed')
    h = torch.full((n,), HORIZONS.index(1), dtype=torch.long, device=DEV)
    # target frame is t=4 from context t=2, so direct h=1 is not right. use t=0 -> 1.
    zt = m.target_encode(ob[:, 3].reshape(-1, 1, 64, 64))
    pred = m.predict(s, act[:, 2], h)
    return float((pred - zt).square().mean()), float(zt.std())


@torch.no_grad()
def score(m, seed):
    return {
        'clean_static_px': readout(m, 0., seed),
        'bg_static_px': readout(m, BG, seed + 200),
        'one_step_mse_cross': one_step(m, 'cross', seed + 400)[0],
    }


def main(dest='bg_invariant_v1', modes=('same',), steps=STEPS):
    out = Path('results') / dest
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    t0 = time.perf_counter()
    for mode in modes:
        for seed in (0, 1, 2):
            m = train(seed, mode, steps=steps)
            row = {'mode': mode, 'seed': seed, 'scores': score(m, 900000 + seed)}
            path = out / f'{mode}_s{seed}.pt'
            torch.save({'model': m.state_dict(), 'mode': mode, 'seed': seed}, path)
            rows.append(row)
            cfg = {'steps': steps, 'batch': BATCH, 'mu': MU, 'bg': BG, 'fresh': FRESH,
                   'horizons': HORIZONS, 'modes': list(modes), 'seeds': (0, 1, 2),
                   'loss': 'normalized target-dimension MSE only for cross_norm; otherwise MJEPA.loss'}
            (out / 'scores.json').write_text(json.dumps({'config': cfg, 'rows': rows,
                                                         'elapsed_s': round(time.perf_counter()-t0, 1)}, indent=2), encoding='utf-8')
            print(row, flush=True)


if __name__ == '__main__':
    dest = sys.argv[1] if len(sys.argv) > 1 else 'bg_invariant_v1'
    modes = tuple(sys.argv[2].split(',')) if len(sys.argv) > 2 and sys.argv[2] else ('same',)
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else STEPS
    main(dest, modes, steps)












