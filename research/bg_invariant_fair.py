"""Fair objective controls for the background-invariant JEPA experiment.

This keeps the two-view computation and the future-embedding-only objective
fixed across conditions.  ``same_*`` feeds identical views to both branches,
while ``cross_*`` gives the branches independent backgrounds.  The ``*_mse``
conditions use raw embedding MSE and ``*_norm`` conditions use the per-target
dimension standardized MSE from ``bg_invariant_jepa.py``.  The action IDM head
is disabled in every condition so the comparison isolates background pairing
and error normalization.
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


def batch_traj(seed, length, batch=BATCH, independent=False):
    a = World(mu=MU, seed=seed, bg_persist=BG, bg_fresh=FRESH, vscale=1).reset(batch)
    b = a.clone()
    if independent:
        b.bg = np.random.default_rng(seed + 1000003).normal(size=a.bg.shape).astype(np.float32)
        b.bg = (b.bg - b.bg.mean(axis=(1, 2), keepdims=True)) / b.bg.std(axis=(1, 2), keepdims=True)
        b.rng = np.random.default_rng(seed + 2000003)
    oa, ob, acts = [a.render()], [b.render()], []
    for _ in range(length):
        act = a.rng.integers(0, 5, batch)
        acts.append(act)
        a.step(act)
        b.step(act)
        oa.append(a.render())
        ob.append(b.render())
    if not independent:
        ob = [x.clone() for x in oa]
    return (torch.stack(oa, 1).to(DEV), torch.stack(ob, 1).to(DEV),
            torch.from_numpy(np.stack(acts, 1)).to(DEV))


def future_loss(m, state, act, hh, target, stu, normalized):
    pred = m.predict(state, act, hh)
    if normalized:
        scale = target.detach().std(0).clamp_min(0.05)
        mse = ((pred - target.detach()) / scale).square().mean()
    else:
        mse = (pred - target.detach()).square().mean()
    var = torch.relu(0.1 - stu.std(0)).mean()
    return mse + 0.1 * var


def train(seed, condition, steps=STEPS):
    independent = condition.startswith('cross')
    normalized = condition.endswith('norm')
    torch.manual_seed(seed)
    m = MJEPA(n_hor=len(HORIZONS)).to(DEV)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                            lr=1.5e-3, weight_decay=1e-4)
    for step in range(steps):
        oa, ob, act = batch_traj(700000 + 10000 * seed + step,
                                 max(HORIZONS) + 4, independent=independent)
        n, L = oa.shape[0], oa.shape[1] - 1
        za = m.encode(oa.reshape(-1, 1, 64, 64)).reshape(n, L + 1, -1)
        zb = m.encode(ob.reshape(-1, 1, 64, 64)).reshape(n, L + 1, -1)
        ta = m.target_encode(oa.reshape(-1, 1, 64, 64)).reshape(n, L + 1, -1)
        tb = m.target_encode(ob.reshape(-1, 1, 64, 64)).reshape(n, L + 1, -1)
        s = m.advance(za[:, 0], za[:, 0])
        sb = m.advance(zb[:, 0], zb[:, 0])
        loss, cnt = 0.0, 0
        for t in range(L - max(HORIZONS) + 1):
            for hi, h in enumerate(HORIZONS):
                hh = torch.full((n,), hi, dtype=torch.long, device=DEV)
                loss = loss + future_loss(m, s, act[:, t], hh, tb[:, t + h], za[:, t + h], normalized)
                loss = loss + future_loss(m, sb, act[:, t], hh, ta[:, t + h], zb[:, t + h], normalized)
                cnt += 1
            s = m.advance(s, za[:, t + 1])
            sb = m.advance(sb, zb[:, t + 1])
        loss = loss / (2 * cnt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.)
        opt.step()
        m.ema_update(.99)
        if (step + 1) % 300 == 0 or step + 1 == steps:
            print(f'{condition} seed={seed} step={step + 1} loss={float(loss):.5f} '
                  f'zstd={float(za.std()):.3f}', flush=True)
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
    x = (tr - tr.mean(0)) / tr.std(0).clamp_min(1e-3)
    y = (ys_tr - ys_tr.mean(0)) / ys_tr.std(0).clamp_min(1e-3)
    reg = 1e-2
    w = torch.linalg.solve(x.T @ x + reg * torch.eye(x.shape[1], device=DEV), x.T @ y)
    xt = (te - tr.mean(0)) / tr.std(0).clamp_min(1e-3)
    pred = xt @ w * ys_tr.std(0) + ys_tr.mean(0)
    return float((pred - ys_te).square().mean().sqrt())


@torch.no_grad()
def embedding_stats(m, seed):
    vals = {}
    for name, bg in (('clean', 0.0), ('bg', BG)):
        w = World(mu=MU, seed=seed, bg_persist=bg, bg_fresh=0, vscale=1).reset(512)
        z = m.encode(w.render().to(DEV))
        vals[f'zstd_{name}_mean'] = float(z.std(0).mean())
        vals[f'zstd_{name}_min'] = float(z.std(0).min())
    return vals


def score(m, seed):
    out = {'clean_static_px': readout(m, 0., seed), 'bg_static_px': readout(m, BG, seed + 200)}
    out.update(embedding_stats(m, seed + 400))
    return out


def main(dest='bg_invariant_fair600_3s', conditions=None):
    out = Path('results') / dest
    out.mkdir(parents=True, exist_ok=False)
    rows, t0 = [], time.perf_counter()
    conditions = conditions or ('same_mse', 'same_norm', 'cross_mse', 'cross_norm')
    for condition in conditions:
        for seed in (0, 1, 2):
            m = train(seed, condition)
            row = {'condition': condition, 'seed': seed, 'scores': score(m, 900000 + seed)}
            torch.save({'model': m.state_dict(), 'condition': condition, 'seed': seed},
                       out / f'{condition}_s{seed}.pt')
            rows.append(row)
            (out / 'scores.json').write_text(json.dumps({
                'config': {'steps': STEPS, 'batch': BATCH, 'objective': 'future embedding MSE + variance only',
                           'two_view_average': True, 'seeds': [0, 1, 2]},
                'rows': rows, 'elapsed_s': round(time.perf_counter() - t0, 1)}, indent=2), encoding='utf-8')
            print(row, flush=True)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'bg_invariant_fair600_3s',
         tuple(sys.argv[2:]) or None)
