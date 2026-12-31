# -*- coding: utf-8 -*-
"""Final full-grid validation (3 worlds x 3 betas x seeds 0..3, T=2000 and T=4000)."""
import json
import sys
import time

import torch

from research.dynamics.mode_gate_phase_transition import build_gate_world
from research.search.ax_lib import AxJEPA, RESULTS_PATH
from research.search.ax_wave1 import BASE, load_done, append_row
from research.search.ax_screen3 import SCREEN
from research.search.ax_wave2 import CTX as CTX2

EXTRA = {
    'preln_base': dict(BASE),
    'd_0_2_4_8_16': dict(BASE, mode='dual', ctx_lags=(0, 2, 4, 8, 16)),
}


def get_candidates(names):
    all_map = {n: dict(BASE, **ov) for n, ov in SCREEN}
    all_map.update(EXTRA)
    return [(n, all_map[n]) for n in names]


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(2)
    names = sys.argv[1].split(',')
    seeds = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [0, 1, 2, 3]
    ws_seeds = (4242, 777, 888)
    betas = (0.1, 0.05, 0.03)
    eval_ts = (2000, 4000)
    done = load_done()

    for cname, kw in get_candidates(names):
        t_c = time.time()
        print(f'##### validating {cname} #####', flush=True)
        for beta in betas:
            worlds = {ws: build_gate_world('cuda', beta=beta, seed=ws) for ws in ws_seeds}
            models = {ws: AxJEPA(worlds[ws], cname, **kw) for ws in ws_seeds}
            for ws in ws_seeds:
                for s in seeds:
                    missing = tuple(T for T in eval_ts if (cname, T, beta, ws, s) not in done)
                    if not missing:
                        continue
                    tr_ts = tuple(t for t in (500, 1000, 2000) if t < max(missing))
                    rows = models[ws].run_multi(missing, seed=s, world_seed=ws, beta=beta, trace_ts=tr_ts)
                    for r in rows:
                        append_row(r)
                        done[(cname, r['T'], beta, ws, s)] = r
            del models
            torch.cuda.empty_cache()
            del worlds
            torch.cuda.empty_cache()
            for T in eval_ts:
                sub = [done[(cname, T, beta, ws, s)] for ws in ws_seeds for s in seeds
                       if (cname, T, beta, ws, s) in done]
                ml = sum(x['lin_M'] for x in sub) / len(sub)
                ma = sum(x['km_ari'] for x in sub) / len(sub)
                wml = min(x['lin_M'] for x in sub)
                wma = min(x['km_ari'] for x in sub)
                print(f'  {cname:22s} b={beta} T={T} n={len(sub)} linM={ml:.3f}(min {wml:.3f}) ARI={ma:.3f}(min {wma:.3f}) elapsed={time.time()-t_c:.0f}s', flush=True)


if __name__ == '__main__':
    main()
