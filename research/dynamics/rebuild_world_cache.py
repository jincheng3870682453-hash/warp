# -*- coding: utf-8 -*-
"""Rebuild simulation world cache files (.pt) deterministically from world_cache_manifest.json.

Every entry in the manifest was verified offline with a tensor-content hash (tensor_sha256)
over the 7 canonical tensors: base_x, eps, spikes, M, D, X, V. Rebuilt worlds are checked
against tensor_sha256 before being moved into the target cache directory, so container
metadata differences from torch.save never cause false mismatches.

Usage:
  python -m research.dynamics.rebuild_world_cache                       # rebuild missing cache files
  python -m research.dynamics.rebuild_world_cache --files gate_world_b0.05_pNone_s4242.pt
  python -m research.dynamics.rebuild_world_cache --workers 6
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CANON_KEYS = ['base_x', 'eps', 'spikes', 'M', 'D', 'X', 'V']

WORKER_CODE = r'''
import json, os, sys
sys.path.insert(0, os.environ['JEPA_REPO_ROOT'])
from research.dynamics.mode_gate_phase_transition import build_gate_world
meta = json.loads(sys.argv[1])
mode = meta['rebuild_mode']
if mode == 'pendulum':
    from research.dynamics.action_physics_v2 import build_pendulum_world
    build_pendulum_world('cpu', n_frames=meta.get('n_frames', 80000), seed=909, act_period=12, act_scale=1.4)
elif mode == 'batched':
    placeholder_beta = -123.456 if meta['beta'] != -123.456 else -123.457
    w0 = build_gate_world('cpu', beta=placeholder_beta, stay_prob=meta['stay_prob'],
                          seed=meta['seed'], n_frames=meta['n_frames'])
    del w0
    w = build_gate_world('cpu', beta=meta['beta'], stay_prob=meta['stay_prob'],
                         seed=meta['seed'], n_frames=meta['n_frames'])
    tmp_dir = os.environ['JEPA_CACHE_DIR']
    dummy_file = os.path.join(tmp_dir, f"gate_world_b{placeholder_beta}_p{meta['stay_prob']}_s{meta['seed']}.pt")
    if os.path.exists(dummy_file):
        os.remove(dummy_file)
else:
    build_gate_world('cpu', beta=meta['beta'], stay_prob=meta['stay_prob'],
                     seed=meta['seed'], n_frames=meta['n_frames'])
'''


def tensor_sha256(world):
    h = hashlib.sha256()
    for k in CANON_KEYS:
        t = world[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def rebuild_one(entry, out_dir):
    import torch
    dest = out_dir / entry['file']
    stage = Path(tempfile.mkdtemp(prefix='.rebuild_', dir=str(out_dir)))
    env = dict(os.environ, JEPA_CACHE_DIR=str(stage), JEPA_REPO_ROOT=str(REPO_ROOT), PYTHONIOENCODING='utf-8')
    try:
        proc = subprocess.run(
            [sys.executable, '-c', WORKER_CODE, json.dumps(entry)],
            cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=900,
        )
        if proc.returncode != 0:
            return entry['file'], False, f'worker exit {proc.returncode}: {proc.stderr[-300:]}'
        built = stage / entry['file']
        if not built.exists():
            return entry['file'], False, 'worker did not produce expected cache file'
        w = torch.load(built, map_location='cpu', weights_only=False)
        digest = tensor_sha256(w)
        del w
        if digest != entry['tensor_sha256']:
            return entry['file'], False, f'tensor_sha256 mismatch: got {digest[:16]}, expected {entry["tensor_sha256"][:16]}'
        shutil.move(str(built), str(dest))
        return entry['file'], True, 'verified tensor_sha256 match'
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description='Deterministically rebuild JEPA simulation world caches')
    ap.add_argument('--manifest', default=str(REPO_ROOT / 'results' / 'first_principles' / 'world_cache_manifest.json'))
    ap.add_argument('--out-dir', default=os.environ.get('JEPA_CACHE_DIR', str(REPO_ROOT / '.cache')))
    ap.add_argument('--files', nargs='*', default=None, help='specific cache filenames to rebuild')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    if args.files:
        wanted = set(args.files)
        todo = [e for e in manifest if e['file'] in wanted]
        missing_names = wanted - {e['file'] for e in todo}
        if missing_names:
            print('Not in manifest:', sorted(missing_names))
    else:
        todo = [e for e in manifest if not (out_dir / e['file']).exists()]

    print(f'Target cache dir: {out_dir} | entries to rebuild: {len(todo)}', flush=True)
    if not todo:
        print('All requested world caches already exist. Nothing to do.')
        return

    n_ok = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(rebuild_one, e, out_dir) for e in todo]
        for fut in as_completed(futs):
            fn, ok, msg = fut.result()
            n_ok += int(ok)
            print(f'[{"OK" if ok else "FAIL"}] {fn}: {msg}', flush=True)
    print(f'Rebuilt and verified {n_ok}/{len(todo)} world caches.')
    sys.exit(0 if n_ok == len(todo) else 1)


if __name__ == '__main__':
    main()
