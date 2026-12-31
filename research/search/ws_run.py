# -*- coding: utf-8 -*-
"""Generic wave runner: python -m research.search.ws_run <config_module> <worker_id> <n_workers> <tag>"""
import importlib
import json
import sys
from pathlib import Path

import torch

from research.dynamics.mode_gate_phase_transition import build_gate_world
from research.search.ws_core import WSJEPA

import os
OUT_DIR = Path(os.environ.get('JEPA_RESULTS_DIR', str(Path(__file__).resolve().parents[2] / 'results' / 'first_principles')))


def save_part(part_path, row):
    rows = json.loads(part_path.read_text(encoding='utf-8')) if part_path.exists() else []
    rows.append(row)
    tmp = part_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(part_path)


def make_row(cname, kw, j, r, beta, ws, T, seed):
    return dict(
        config_name=cname, beta=beta, world_seed=ws, seed=seed, T=T,
        ctx=kw.get('ctx', 1), lag=kw.get('lag', 8),
        obs_mode=kw.get('obs_mode', 'uniform'),
        pools=list(kw.get('pools', ())) if kw.get('pools') else None,
        hor=list(j.hor_list) if len(j.hor_list) > 1 else kw.get('hor', 4),
        arch=dict(dz=kw.get('dz', 64), hid=kw.get('hid', 256),
                  n_blocks=kw.get('n_blocks', 2), arch=kw.get('arch', 'preln')),
        ema_schedule=kw.get('ema_schedule', kw.get('ema', 0.99)),
        lr_schedule=kw.get('lr_schedule', 'const'),
        lr=kw.get('lr', 1.5e-3), weight_decay=kw.get('weight_decay', 1e-4),
        bs=kw.get('bs', 128),
        hor_weights=kw.get('hor_weights', None),
        lin_M=r['lin_M'], km_ari=r['km_ari'], R2_D=r['R2_D'],
        pred_mse=r['pred_mse'], trace=r['trace'], sec=r['sec'],
    )


def main():
    mod_name, wid, nw, tag = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    mod = importlib.import_module(mod_name if '.' in mod_name else f'research.search.{mod_name}')
    CONFIGS = mod.CONFIGS
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    part_path = OUT_DIR / f'ws_part_{tag}_{wid}.json'
    done = set()
    if part_path.exists():
        for r in json.loads(part_path.read_text(encoding='utf-8')):
            done.add((r['config_name'], r['beta'], r['world_seed'], r['seed'], r['T']))
    worlds = {}
    my_configs = [c for i, c in enumerate(CONFIGS) if i % nw == wid]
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
                row = make_row(cname, kw, j, r, beta, ws, T, seed)
                save_part(part_path, row)
                print(f"{cname:26s} b={beta:.2f} ws={ws} s={seed} T={T:5d} linM={r['lin_M']:.4f} ARI={r['km_ari']:.4f} "
                      f"R2D={r['R2_D']:.3f} ({r['sec']}s)", flush=True)
                del j
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
