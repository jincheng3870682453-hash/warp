# -*- coding: utf-8 -*-
"""Wave 3 screen: 10 dual-path recipes on hard betas (0.05, 0.03), T=2000 & T=4000 in one pass."""
import sys
import time

import torch

from research.dynamics.mode_gate_phase_transition import build_gate_world
from research.search.ax_lib import AxJEPA
from research.search.ax_wave1 import BASE, load_done, append_row

C8 = tuple(range(9))
SCREEN = [
    ('s_dense8', dict(mode='dual', ctx_lags=C8)),
    ('s_dense16', dict(mode='dual', ctx_lags=tuple(range(17)))),
    ('s_dense32s2', dict(mode='dual', ctx_lags=tuple(range(0, 33, 2)))),
    ('s_dense8_b1', dict(mode='dual', ctx_lags=C8, blocks=1)),
    ('s_dense8_dz32', dict(mode='dual', ctx_lags=C8, dz=32)),
    ('s_dense8_dz96', dict(mode='dual', ctx_lags=C8, dz=96)),
    ('s_dense8_dz128', dict(mode='dual', ctx_lags=C8, dz=128)),
    ('s_dense8_ema995', dict(mode='dual', ctx_lags=C8, ema=0.995)),
    ('s_dense8_lr25', dict(mode='dual', ctx_lags=C8, lr=2.5e-3)),
    ('s_dense8_outln_hid', dict(mode='dual', ctx_lags=C8, out_ln='hid')),
    ('s_dense8_outln_dz', dict(mode='dual', ctx_lags=C8, out_ln='dz')),
    ('s_dense8_hor8', dict(mode='dual', ctx_lags=C8, hors=(8,))),
]


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(2)
    only = sys.argv[1].split(',') if len(sys.argv) > 1 and sys.argv[1] != 'all' else None
    betas = [float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [0.05, 0.03]
    seeds = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [0, 1]
    eval_ts = (2000, 4000)
    ws_seeds = (4242, 777, 888)
    done = load_done()

    worlds = {b: {ws: build_gate_world('cuda', beta=b, seed=ws) for ws in ws_seeds} for b in betas}
    for cname, over in SCREEN:
        if only and cname not in only:
            continue
        kw = dict(BASE)
        kw.update(over)
        t_start = time.time()
        for beta in betas:
            models = {ws: AxJEPA(worlds[beta][ws], cname, **kw) for ws in ws_seeds}
            for ws in ws_seeds:
                for s in seeds:
                    missing = tuple(T for T in eval_ts if (cname, T, beta, ws, s) not in done)
                    if not missing:
                        continue
                    tr_ts = (500, 1000) if 2000 in missing else (2000,)
                    rows = models[ws].run_multi(missing, seed=s, world_seed=ws, beta=beta, trace_ts=tr_ts)
                    for r in rows:
                        append_row(r)
                        done[(cname, r['T'], beta, ws, s)] = r
            del models
            torch.cuda.empty_cache()
            for T in eval_ts:
                sub = [done[(cname, T, beta, ws, s)] for ws in ws_seeds for s in seeds
                       if (cname, T, beta, ws, s) in done]
                if sub:
                    ml = sum(x['lin_M'] for x in sub) / len(sub)
                    ma = sum(x['km_ari'] for x in sub) / len(sub)
                    wml = min(x['lin_M'] for x in sub)
                    wma = min(x['km_ari'] for x in sub)
                    print(f'  {cname:22s} b={beta} T={T} n={len(sub)} linM={ml:.3f}(min {wml:.3f}) ARI={ma:.3f}(min {wma:.3f}) sec={time.time()-t_start:.0f}', flush=True)


if __name__ == '__main__':
    main()
