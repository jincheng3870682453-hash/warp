"""Visual latent sustain (remanence) and critical nucleation experiments on CUDA.

Extends visual_phase_crystallization.py with:
  1. sustain: load trained visual checkpoints (e.g. crystallized hard_nce models)
     and continue training on reduced / zero regularization (bare w=0, sigreg)
     to test whether CNN lattices self-sustain like linear-phase remanence or melt.
  2. nucleation: equal-budget contrastive seed length sweep (t_seed) into a fixed
     final objective (e.g. sigreg w=0.1), tracing the S-shaped nucleation curve.

Usage (RTX 4060):
  python research/visual_phase_sustain.py --part sustain,nucleation --workers 4 --device cuda --amp
"""
import argparse
import copy
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'research'))

from visual_phase_crystallization import (  # noqa: E402
    VisualPhaseJEPA, VisualTernaryWorld, train_visual, evaluate_visual_model,
    _enable_cuda_fastmath,
)

_WORKER_WORLD = None


def _worker_init(device):
    torch.set_num_threads(1)
    _enable_cuda_fastmath(device)
    global _WORKER_WORLD
    _WORKER_WORLD = VisualTernaryWorld(device=device, n_pool=32)


def _atomic_write(path, rows):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    os.replace(str(tmp), str(path))


def run_sustain_one(task):
    src_ckpt, tag_prefix, reg, w, steps, lr, device, amp, seed = task
    torch.manual_seed(seed)
    model = VisualPhaseJEPA(n_slots=4, l=8).to(device)
    blob = torch.load(str(src_ckpt), map_location='cpu', weights_only=False)
    model.load_state_dict(blob['state_dict'])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    track_steps = list(range(max(1, steps // 6), steps + 1, max(1, steps // 6)))
    track_steps[-1] = steps
    track_steps = sorted(set(track_steps))
    t0 = time.time()
    _, hist = train_visual(model, _WORKER_WORLD, reg, w, steps, lr=lr, batch_size=128,
                           seed=seed * 977 + 31, device=device, amp=amp, opt=opt,
                           track_steps=track_steps)
    metrics = evaluate_visual_model(model, _WORKER_WORLD, device=device, do_plan=True,
                                    mpc_ep=128, n_cand=256)
    tag = f'sustain_{tag_prefix}_to_{reg}_w{w}_s{seed}'
    row = dict(tag=tag, part='sustain', src_ckpt=str(src_ckpt), from_tag=blob.get('row', {}).get('tag', tag_prefix),
               reg=reg, w=w, proto='sustain_from_ckpt', seed=seed, steps=steps,
               elapsed_s=round(time.time() - t0, 2), track=hist, **metrics)
    print(f"[{tag}] read={row['z_readout']:.3f} plan={row.get('plan_succ', 0):.3f} "
          f"erank={row['erank']:.2f} cos={row['same_state_cos']:.3f} kt={row['k_topo']} ({row['elapsed_s']}s)",
          flush=True)
    return row


def run_nucleation_one(task):
    reg, w, t_seed, total, seed, lr, device, amp = task
    torch.manual_seed(seed * 100 + 11)
    model = VisualPhaseJEPA(n_slots=4, l=8).to(device)
    t0 = time.time()
    track_all = []
    if t_seed > 0:
        opt_s = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        _, h0 = train_visual(model, _WORKER_WORLD, 'hard_nce', 1.0, t_seed, lr=lr, batch_size=128,
                             seed=seed * 1000 + 5, device=device, amp=amp, opt=opt_s, track_steps=[t_seed])
        track_all += h0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rem = total - t_seed
    tpts = sorted(set(max(1, int(rem * f)) for f in (0.33, 0.67, 1.0)))
    _, h1 = train_visual(model, _WORKER_WORLD, reg, w, rem, lr=lr, batch_size=128,
                         seed=seed * 1000 + 82, device=device, amp=amp, opt=opt, track_steps=tpts)
    track_all += h1
    metrics = evaluate_visual_model(model, _WORKER_WORLD, device=device, do_plan=True,
                                    mpc_ep=128, n_cand=256)
    tag = f'nucleus_{reg}_w{w}_ts{t_seed}_s{seed}'
    row = dict(tag=tag, part='nucleation', reg=reg, w=w, proto='nucleation_sweep', t_seed=t_seed,
               seed=seed, steps=total, elapsed_s=round(time.time() - t0, 2), track=track_all, **metrics)
    print(f"[{tag}] read={row['z_readout']:.3f} plan={row.get('plan_succ', 0):.3f} "
          f"erank={row['erank']:.2f} cos={row['same_state_cos']:.3f} kt={row['k_topo']} ({row['elapsed_s']}s)",
          flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='sustain,nucleation')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--ckpt-dir', default=str(ROOT / 'results' / 'visual_phase' / 'ckpts'))
    ap.add_argument('--source-tags', default=None, help='Comma-separated checkpoint tags to sustain from')
    ap.add_argument('--nucleation-targets', default='sigreg:0.1,sigreg:0.03')
    ap.add_argument('--t-seeds', default='50,100,200,400,800')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--out-dir', default=str(ROOT / 'results' / 'visual_phase'))
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(',')]
    parts = set(args.part.split(','))

    if 'sustain' in parts:
        ckpt_dir = Path(args.ckpt_dir)
        if args.source_tags:
            src_tags = args.source_tags.split(',')
        else:
            # Auto-pick best crystallized checkpoints (highest cos with readout>=0.4)
            json_files = list(out_dir.glob('visual_phase_*_cuda.json'))
            cands = []
            for jf in json_files:
                if jf.name.endswith('.tmp'):
                    continue
                for r in json.loads(jf.read_text(encoding='utf-8')):
                    if r['same_state_cos'] >= 0.95 and r['z_readout'] >= 0.4:
                        cands.append(r)
            cands.sort(key=lambda r: (r['same_state_cos'], r['z_readout']), reverse=True)
            src_tags = []
            for r in cands:
                if r['tag'] not in src_tags:
                    src_tags.append(r['tag'])
                if len(src_tags) >= 2:
                    break
            if not src_tags:
                src_tags = ['hard_nce_w3.0_scratch_s0', 'hard_nce_w1.0_scratch_s0']
            print('Selected source checkpoints for sustain:', src_tags, flush=True)

        targets = [('bare', 0.0), ('sigreg', 0.03), ('sigreg', 0.1)]
        tasks = []
        for tag in src_tags:
            p = ckpt_dir / f'{tag}.pt'
            if not p.exists():
                print(f'Skip missing checkpoint {p}', flush=True)
                continue
            for reg, w in targets:
                for s in seeds:
                    tasks.append((str(p), tag, reg, w, args.steps, args.lr, args.device, args.amp, s))

        out_path = out_dir / 'visual_sustain_cuda.json'
        done = {}
        if args.resume and out_path.exists():
            done = {r['tag']: r for r in json.loads(out_path.read_text(encoding='utf-8'))}
        pending = [t for t in tasks if f'sustain_{t[1]}_to_{t[2]}_w{t[3]}_s{t[8]}' not in done]
        t0 = time.time()
        if pending:
            with mp.get_context('spawn').Pool(args.workers, initializer=_worker_init, initargs=(args.device,)) as pool:
                for i, row in enumerate(pool.imap_unordered(run_sustain_one, pending), 1):
                    done[row['tag']] = row
                    _atomic_write(out_path, list(done.values()))
                    print(f'Sustain progress {i}/{len(pending)} ({time.time() - t0:.0f}s)', flush=True)
        _atomic_write(out_path, list(done.values()))

    if 'nucleation' in parts:
        targets = []
        for item in args.nucleation_targets.split(','):
            r, w = item.split(':')
            targets.append((r, float(w)))
        t_seeds = [int(x) for x in args.t_seeds.split(',')]
        tasks = []
        for reg, w in targets:
            for ts in t_seeds:
                for s in seeds:
                    tasks.append((reg, w, ts, args.steps, s, args.lr, args.device, args.amp))

        out_path = out_dir / 'visual_nucleation_cuda.json'
        done = {}
        if args.resume and out_path.exists():
            done = {r['tag']: r for r in json.loads(out_path.read_text(encoding='utf-8'))}
        pending = [t for t in tasks if f'nucleus_{t[0]}_w{t[1]}_ts{t[2]}_s{t[4]}' not in done]
        t0 = time.time()
        if pending:
            with mp.get_context('spawn').Pool(args.workers, initializer=_worker_init, initargs=(args.device,)) as pool:
                for i, row in enumerate(pool.imap_unordered(run_nucleation_one, pending), 1):
                    done[row['tag']] = row
                    _atomic_write(out_path, list(done.values()))
                    print(f'Nucleation progress {i}/{len(pending)} ({time.time() - t0:.0f}s)', flush=True)
        _atomic_write(out_path, list(done.values()))


if __name__ == '__main__':
    main()
