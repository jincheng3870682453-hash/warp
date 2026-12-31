# -*- coding: utf-8 -*-
"""Wave 2: focused dual-path structural screening on beta=0.03 (hardest)."""
import sys
import time

import torch

from research.dynamics.mode_gate_phase_transition import build_gate_world
from research.search.ax_lib import AxJEPA
from research.search.ax_wave1 import BASE, load_done, append_row

CTX = (0, 2, 4, 8, 16)

STRUCT = [
    ('base', {}),
    ('d_ref', dict(mode='dual', ctx_lags=CTX)),
    ('d_short', dict(mode='dual', ctx_lags=(0, 1, 2, 4, 8))),
    ('d_dense8', dict(mode='dual', ctx_lags=tuple(range(9)))),
    ('d_dense16', dict(mode='dual', ctx_lags=tuple(range(0, 17, 2)))),
    ('d_mid_3_24', dict(mode='dual', ctx_lags=(0, 3, 6, 12, 24))),
    ('d_mid_2_16', dict(mode='dual', ctx_lags=(0, 2, 4, 6, 8, 10, 12, 16))),
    ('d_l_0_4_8_16_32', dict(mode='dual', ctx_lags=(0, 4, 8, 16, 32))),
    ('d_l_0_6_12_24', dict(mode='dual', ctx_lags=(0, 6, 12, 24))),
    ('d_8lags_32', dict(mode='dual', ctx_lags=(0, 2, 4, 8, 16, 24, 32, 40))),
    ('d_b1', dict(mode='dual', ctx_lags=CTX, blocks=1)),
    ('d_b3', dict(mode='dual', ctx_lags=CTX, blocks=3)),
    ('d_hid512', dict(mode='dual', ctx_lags=CTX, hid=512)),
    ('d_dz32', dict(mode='dual', ctx_lags=CTX, dz=32)),
    ('d_dz96', dict(mode='dual', ctx_lags=CTX, dz=96)),
    ('d_dz128', dict(mode='dual', ctx_lags=CTX, dz=128)),
    ('d_fuse_concat', dict(mode='dual', ctx_lags=CTX, fuse='concat')),
    ('d_scale05', dict(mode='dual', ctx_lags=CTX, branch_scale=0.5)),
    ('d_scale2', dict(mode='dual', ctx_lags=CTX, branch_scale=2.0)),
    ('d_blockmlp', dict(mode='dual', ctx_lags=CTX, block_kind='mlp')),
]

HYPER = [
    ('h_outln_hid', dict(mode='dual', ctx_lags=CTX, out_ln='hid')),
    ('h_outln_dz', dict(mode='dual', ctx_lags=CTX, out_ln='dz')),
    ('h_ema98', dict(mode='dual', ctx_lags=CTX, ema=0.98)),
    ('h_ema995', dict(mode='dual', ctx_lags=CTX, ema=0.995)),
    ('h_ema997', dict(mode='dual', ctx_lags=CTX, ema=0.997)),
    ('h_lr3e3', dict(mode='dual', ctx_lags=CTX, lr=3e-3)),
    ('h_lr1e3', dict(mode='dual', ctx_lags=CTX, lr=1e-3)),
    ('h_hor2', dict(mode='dual', ctx_lags=CTX, hors=(2,))),
    ('h_hor8', dict(mode='dual', ctx_lags=CTX, hors=(8,))),
    ('h_hor6', dict(mode='dual', ctx_lags=CTX, hors=(6,))),
    ('h_wd0', dict(mode='dual', ctx_lags=CTX, wd=0.0)),
    ('h_predres', dict(mode='dual', ctx_lags=CTX, pred_type='res')),
    ('h_pred512', dict(mode='dual', ctx_lags=CTX, pred_hid=512)),
    ('h_scale15', dict(mode='dual', ctx_lags=CTX, branch_scale=1.5)),
    ('h_hid512', dict(mode='dual', ctx_lags=CTX, hid=512)),
    ('h_b3', dict(mode='dual', ctx_lags=CTX, blocks=3)),
]


def run_group(configs, betas, Ts=(2000,), ws_seeds=(4242, 777, 888), seeds=(0, 1, 2, 3)):
    torch.backends.cuda.matmul.allow_tf32 = True
    done = load_done()
    for beta in betas:
        worlds = {ws: build_gate_world('cuda', beta=beta, seed=ws) for ws in ws_seeds}
        for cname, over in configs:
            kw = dict(BASE)
            kw.update(over)
            jobs = [(T, ws, s) for T in Ts for ws in ws_seeds for s in seeds
                    if (cname, T, beta, ws, s) not in done]
            if not jobs:
                continue
            t_start = time.time()
            models = {ws: AxJEPA(worlds[ws], cname, **kw) for ws in ws_seeds}
            print(f'=== {cname} beta={beta} Ts={Ts} ({len(jobs)} jobs) ===', flush=True)
            for (T, ws, s) in jobs:
                r = models[ws].run_job(T, s, world_seed=ws, beta=beta,
                                       milestones=tuple(m for m in (500, 1000, 2000, 4000) if m <= T))
                append_row(r)
                done[(cname, T, beta, ws, s)] = r
            for T in Ts:
                sub = [done[(cname, T, beta, ws, s)] for ws in ws_seeds for s in seeds
                       if (cname, T, beta, ws, s) in done]
                if len(sub) == len(ws_seeds) * len(seeds):
                    ml = sum(x['lin_M'] for x in sub) / len(sub)
                    ma = sum(x['km_ari'] for x in sub) / len(sub)
                    wml = min(x['lin_M'] for x in sub)
                    wma = min(x['km_ari'] for x in sub)
                    print(f'  {cname:22s} b={beta} T={T} linM={ml:.3f}(min {wml:.3f}) ARI={ma:.3f}(min {wma:.3f}) sec={time.time()-t_start:.0f}', flush=True)
            del models
            torch.cuda.empty_cache()
        del worlds
        torch.cuda.empty_cache()


if __name__ == '__main__':
    group = sys.argv[1] if len(sys.argv) > 1 else 'struct'
    betas = [float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [0.03]
    Ts = tuple(int(x) for x in sys.argv[3].split(',')) if len(sys.argv) > 3 else (2000,)
    cfgs = dict(STRUCT + HYPER)
    if group == 'struct':
        sel = STRUCT
    elif group == 'hyper':
        sel = HYPER
    else:
        names = group.split(',')
        sel = [(n, cfgs[n]) for n in names]
    run_group(sel, betas, Ts)
