# -*- coding: utf-8 -*-
"""
Wave 3: (A) minimal teacher-bank ablation on res64 skeleton (which branches are strictly necessary?);
(B) extreme weak-signal test beta=0.02 (dead for single slow EMA at T=16k).
Pure MSE only, decoy 100% ON from step 0.
"""
import json
from pathlib import Path

import torch

from research.dynamics.mode_gate_phase_transition import build_gate_world
from research.bootstrap.arch_endogenous_v1 import ArchJEPA

OUT_DIR = Path(__file__).resolve().parents[2] / 'results/first_principles'


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    out_path = OUT_DIR / 'fp_arch_v3_minimal_and_limit.json'
    rows = json.loads(out_path.read_text(encoding='utf-8')) if out_path.exists() else []
    done = {(r['name'], r['beta'], r['T'], r['seed']) for r in rows}
    seeds = [0, 1, 2, 3]

    # A: bank composition ablation on res64, T=4000, beta in {0.05, 0.1}
    banks = {
        'b_2_mid_frz':    (0.995, 1.0),
        'b_2_slow_frz':   (0.9995, 1.0),
        'b_2_mid_slow':   (0.995, 0.9995),
        'b_3_no_frz':     (0.995, 0.999, 0.9998),
        'b_3_no_mid':     (0.999, 0.9998, 1.0),
        'b_4_wide_lad':   (0.99, 0.995, 0.9995, 1.0),
    }
    worlds = {b: build_gate_world('cuda', beta=b) for b in (0.05, 0.1)}
    for cname, emas in banks.items():
        grps = {b: ArchJEPA(worlds[b], cname, ema_list=emas, enc_type='res', dz=64) for b in worlds}
        for b in worlds:
            for seed in seeds:
                if (cname, b, 4000, seed) in done:
                    continue
                r = grps[b].run_job(4000, seed)
                r['beta'] = b
                r['kw'] = dict(ema_list=list(emas), enc_type='res', dz=64)
                rows.append(r)
                done.add((cname, b, 4000, seed))
            sub = [x for x in rows if x['name'] == cname and x['beta'] == b and x['T'] == 4000]
            print(f"ABL {cname:15s} b={b}: linM={sum(x['lin_M'] for x in sub)/4:.3f} ARI={sum(x['km_ari'] for x in sub)/4:.3f}", flush=True)
        tmp = out_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
        tmp.replace(out_path)

    # B: extreme weak signal beta=0.02, T=16000
    w002 = build_gate_world('cuda', beta=0.02)
    for cname, kw in [
        ('lim_res64_bankB', dict(ema_list=(0.995, 0.9995, 1.0), enc_type='res', dz=64)),
        ('lim_res128_bankB', dict(ema_list=(0.995, 0.9995, 1.0), enc_type='res', dz=128)),
        ('lim_res128_wide', dict(ema_list=(0.99, 0.995, 0.9995, 1.0), enc_type='res', dz=128)),
    ]:
        grp = ArchJEPA(w002, cname, **kw)
        for seed in seeds:
            if (cname, 0.02, 16000, seed) in done:
                continue
            r = grp.run_job(16000, seed, milestones=(2000, 4000, 8000, 12000, 16000))
            r['beta'] = 0.02
            r['kw'] = {k: list(v) if isinstance(v, tuple) else v for k, v in kw.items()}
            rows.append(r)
            done.add((cname, 0.02, 16000, seed))
            tmp = out_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
            tmp.replace(out_path)
        sub = [x for x in rows if x['name'] == cname and x['beta'] == 0.02 and x['T'] == 16000]
        print(f"LIM {cname} b=0.02 T=16000: linM={[x['lin_M'] for x in sub]} ARI={[x['km_ari'] for x in sub]}", flush=True)


if __name__ == '__main__':
    main()
