# -*- coding: utf-8 -*-
"""Wave 1: broad pure-MSE architecture screening on hard betas (0.05, 0.03) at T=2000."""
import json
import sys
import time
from pathlib import Path

import torch

from research.dynamics.mode_gate_phase_transition import build_gate_world
from research.search.ax_lib import AxJEPA, RESULTS_PATH

BASE = dict(dz=64, hid=256, blocks=2, block_kind='lin', mode='plain', ctx_lags=(),
            fuse='sum', out_ln='none', hors=(4,), pred_type='mlp', pred_hid=256,
            ema=0.99, lr=1.5e-3, wd=1e-4, bs=128)

CONFIGS = [
    ('base', {}),
    ('mh_4_16', dict(hors=(4, 16))),
    ('mh_2_4_8_16', dict(hors=(2, 4, 8, 16))),
    ('mh_4_12_32', dict(hors=(4, 12, 32))),
    ('mh_4_32', dict(hors=(4, 32))),
    ('dual_0_4_8_16', dict(mode='dual', ctx_lags=(0, 4, 8, 16))),
    ('dual_0_8_16_32', dict(mode='dual', ctx_lags=(0, 8, 16, 32))),
    ('dual_0_2_4_8_16', dict(mode='dual', ctx_lags=(0, 2, 4, 8, 16))),
    ('plain_cat_0_4_8_16', dict(mode='plain', ctx_lags=(0, 4, 8, 16))),
    ('plain_cat_0_8_16_32', dict(mode='plain', ctx_lags=(0, 8, 16, 32))),
    ('dual_0_8_16_32_mh', dict(mode='dual', ctx_lags=(0, 8, 16, 32), hors=(4, 16))),
    ('dual_0_4_8_16_mh4', dict(mode='dual', ctx_lags=(0, 4, 8, 16), hors=(2, 4, 8, 16))),
    ('plain_b3', dict(blocks=3)),
    ('plain_b4', dict(blocks=4)),
    ('plain_hid512', dict(hid=512)),
    ('plain_dz128', dict(dz=128)),
    ('dual_dz96_hid512', dict(mode='dual', ctx_lags=(0, 4, 8, 16), dz=96, hid=512)),
    ('outln_hid', dict(out_ln='hid')),
    ('dual_outln_hid', dict(mode='dual', ctx_lags=(0, 4, 8, 16), out_ln='hid')),
    ('dual_outln_dz', dict(mode='dual', ctx_lags=(0, 4, 8, 16), out_ln='dz')),
    ('pred_res', dict(pred_type='res')),
    ('dual_pred_res_mh', dict(mode='dual', ctx_lags=(0, 4, 8, 16), pred_type='res', hors=(4, 16))),
    ('block_mlp', dict(block_kind='mlp')),
    ('dual_block_mlp', dict(mode='dual', ctx_lags=(0, 4, 8, 16), block_kind='mlp')),
    ('base_ema995', dict(ema=0.995)),
    ('mh_ema995', dict(hors=(4, 16), ema=0.995)),
]


def load_done():
    if not RESULTS_PATH.exists():
        return {}
    rows = json.loads(RESULTS_PATH.read_text(encoding='utf-8'))
    return {(r['name'], r['T'], r['beta'], r['world_seed'], r['seed']): r for r in rows}


def append_row(r):
    existing = json.loads(RESULTS_PATH.read_text(encoding='utf-8')) if RESULTS_PATH.exists() else []
    existing.append(r)
    tmp = RESULTS_PATH.with_suffix('.tmp')
    tmp.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(RESULTS_PATH)


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    only = set(sys.argv[1].split(',')) if len(sys.argv) > 1 else None
    betas = [float(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [0.05, 0.03]
    Ts = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [2000]
    seeds = [0, 1, 2, 3]
    ws_seeds = [4242, 777, 888]
    done = load_done()

    for beta in betas:
        worlds = {ws: build_gate_world('cuda', beta=beta, seed=ws) for ws in ws_seeds}
        for cname, over in CONFIGS:
            if only and cname not in only:
                continue
            kw = dict(BASE)
            kw.update(over)
            jobs = [(ws, T, s) for T in Ts for ws in ws_seeds for s in seeds
                    if (cname, T, beta, ws, s) not in done]
            if not jobs:
                continue
            t_start = time.time()
            models = {ws: AxJEPA(worlds[ws], cname, **kw) for ws in ws_seeds}
            print(f'=== {cname} beta={beta} Ts={Ts} ({len(jobs)} jobs) ===', flush=True)
            for (ws, T, s) in jobs:
                r = models[ws].run_job(T, s, world_seed=ws, beta=beta,
                                       milestones=tuple(m for m in (500, 1000, 2000, 4000) if m <= T))
                append_row(r)
                done[(cname, T, beta, ws, s)] = r
            for T in Ts:
                sub = [done[(cname, T, beta, ws, s)] for ws in ws_seeds for s in seeds
                       if (cname, T, beta, ws, s) in done]
                if sub:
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
    main()
