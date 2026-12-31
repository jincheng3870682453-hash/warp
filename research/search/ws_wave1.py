# -*- coding: utf-8 -*-
"""Wave 1 screening for weak-signal endogenous crystallization."""
import json
import sys
import time
from pathlib import Path

import torch

from research.dynamics.mode_gate_phase_transition import build_gate_world
from research.search.ws_core import WSJEPA

OUT_DIR = Path(__file__).resolve().parents[2] / 'results/first_principles'


def save_part(part_path, row):
    rows = json.loads(part_path.read_text(encoding='utf-8')) if part_path.exists() else []
    rows.append(row)
    tmp = part_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(part_path)


# (config_name, arch_kw, [(beta, world_seed, T, [seeds]), ...])
CONFIGS = [
    # C0: pure ctx multi-frame single horizon ema 0.99 (isolate ctx effect)
    ('c4l8_h4_e99', dict(ctx=4, lag=8, hor=4, ema=0.99),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),
    ('c8l8_h4_e99', dict(ctx=8, lag=8, hor=4, ema=0.99),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),
    ('c4l16_h4_e99', dict(ctx=4, lag=16, hor=4, ema=0.99),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),

    # Multi-horizon with ctx=4 lag=8 variants (pure arch + pure MSE)
    ('c4l8_mh141664_e99', dict(ctx=4, lag=8, multi_hor=[1, 4, 16, 64], ema=0.99),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),
    ('c8l8_mh141664_e99', dict(ctx=8, lag=8, multi_hor=[1, 4, 16, 64], ema=0.99),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),
    ('c4l16_mh141664_e99', dict(ctx=4, lag=16, multi_hor=[1, 4, 16, 64], ema=0.99),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),
    ('c4l8_mh41632_e99', dict(ctx=4, lag=8, multi_hor=[4, 16, 32], ema=0.99),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),
    ('c4l8_mh4163264_e99', dict(ctx=4, lag=8, multi_hor=[4, 16, 32, 64], ema=0.99),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),

    # lr / weight decay / dz variations to speed nucleation
    ('c4l8_mh_lr25_wd0', dict(ctx=4, lag=8, multi_hor=[1, 4, 16, 64], ema=0.99, lr=2.5e-3, weight_decay=0.0),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),
    ('c4l8_mh_wlong', dict(ctx=4, lag=8, multi_hor=[1, 4, 16, 64], hor_weights=[0.25, 0.25, 1.0, 1.5], ema=0.99),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),
    ('c4l8_mh_dz32', dict(ctx=4, lag=8, multi_hor=[1, 4, 16, 64], dz=32, ema=0.99),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),
    ('c4l8_mh_deep4', dict(ctx=4, lag=8, multi_hor=[1, 4, 16, 64], n_blocks=4, hid=384, dz=128, ema=0.99),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),

    # Schedules (engineering clock/lr, explicitly labeled)
    ('c4l8_mh_lr_cos', dict(ctx=4, lag=8, multi_hor=[1, 4, 16, 64], ema=0.99, lr_schedule='cosine'),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),
    ('c4l8_mh_ema_sched', dict(ctx=4, lag=8, multi_hor=[1, 4, 16, 64], ema_schedule=[0.99, 0.998], lr=2e-3, weight_decay=1e-5),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),
    ('c4l8_mh_e995_wd0', dict(ctx=4, lag=8, multi_hor=[1, 4, 16, 64], ema=0.995, weight_decay=1e-5, lr=2.5e-3),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),
    ('dual_c4l8_mh', dict(ctx=4, lag=8, arch='dual', multi_hor=[1, 4, 16, 64], ema=0.99, lr=2e-3),
     [(0.02, 4242, 16000, [0, 1]), (0.03, 777, 8000, [0, 1])]),
]


def main():
    wid = int(sys.argv[1])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    part_path = OUT_DIR / f'ws_part_w1_{wid}.json'
    done = set()
    if part_path.exists():
        for r in json.loads(part_path.read_text(encoding='utf-8')):
            done.add((r['config_name'], r['beta'], r['world_seed'], r['seed'], r['T']))
    worlds = {}
    my_configs = [c for i, c in enumerate(CONFIGS) if i % 2 == wid]
    for cname, kw, jobs in my_configs:
        for (beta, ws, T, seeds) in jobs:
            for seed in seeds:
                if (cname, beta, ws, seed, T) in done:
                    continue
                key = (beta, ws)
                if key not in worlds:
                    worlds[key] = build_gate_world('cuda', beta=beta, seed=ws)
                j = WSJEPA(worlds[key], **kw)
                r = j.run_job(T, seed)
                row = dict(
                    config_name=cname, beta=beta, world_seed=ws,
                    ctx=kw.get('ctx', 1), lag=kw.get('lag', 8),
                    hor=list(j.hor_list) if len(j.hor_list) > 1 else kw.get('hor', 4),
                    arch=dict(dz=kw.get('dz', 64), hid=kw.get('hid', 256),
                              n_blocks=kw.get('n_blocks', 2), arch=kw.get('arch', 'preln')),
                    ema_schedule=kw.get('ema_schedule', kw.get('ema', 0.99)),
                    lr_schedule=kw.get('lr_schedule', 'const'),
                    lr=kw.get('lr', 1.5e-3), weight_decay=kw.get('weight_decay', 1e-4),
                    hor_weights=kw.get('hor_weights', None),
                    **r,
                )
                save_part(part_path, row)
                print(f"{cname:22s} b={beta:.2f} ws={ws} s={seed} T={T:5d} linM={r['lin_M']:.4f} ARI={r['km_ari']:.4f} "
                      f"R2D={r['R2_D']:.3f} ({r['sec']}s)", flush=True)
                del j
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
