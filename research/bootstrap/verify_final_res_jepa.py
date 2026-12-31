# -*- coding: utf-8 -*-
"""Final verification of the minimal Residual-JEPA architecture (PreLNResEnc-64, single standard EMA=0.99, pure MSE).
Decoy 100% ON from step 0. Tests standard EMA 0.99 across betas and on an independent world (seed=777).
"""
import json
import statistics as st
from pathlib import Path

import torch

from research.dynamics.mode_gate_phase_transition import build_gate_world
from research.bootstrap.arch_endogenous_v1 import ArchJEPA

OUT = Path(__file__).resolve().parents[2] / 'results/first_principles/fp_final_res_jepa_verify.json'


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    rows = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else []
    done = {(r['world_seed'], r['beta'], r['T'], r['ema'], r['seed']) for r in rows}
    ms_all = (500, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000)

    jobs = [
        # (world_seed, beta, T, ema)
        (4242, 0.1, 4000, 0.99),
        (4242, 0.05, 4000, 0.99),
        (4242, 0.05, 8000, 0.99),
        (4242, 0.03, 8000, 0.99),
        (4242, 0.02, 16000, 0.99),
        # fresh independent world (new Q_obs, new decoy, new pendulum trajectory)
        (777, 0.1, 4000, 0.99),
        (777, 0.05, 8000, 0.99),
        (777, 0.03, 8000, 0.99),
    ]
    worlds = {}
    for ws, b, T, ema in jobs:
        if ws not in worlds:
            worlds[ws] = {bb: build_gate_world('cuda', beta=bb, seed=ws) for bb in [0.02, 0.03, 0.05, 0.1]}
        grp = ArchJEPA(worlds[ws][b], f'res_preln64_e{ema}', ema_list=(ema,), enc_type='res_preln', dz=64)
        for seed in [0, 1, 2, 3]:
            if (ws, b, T, ema, seed) in done:
                continue
            ms = tuple(m for m in ms_all if m <= T)
            r = grp.run_job(T, seed, milestones=ms)
            r.update(world_seed=ws, beta=b, T=T, ema=ema)
            rows.append(r)
            done.add((ws, b, T, ema, seed))
            tmp = OUT.with_suffix('.tmp')
            tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
            tmp.replace(OUT)
        sub = [x for x in rows if x['world_seed'] == ws and x['beta'] == b and x['T'] == T and x['ema'] == ema]
        print(f"FINAL ws={ws} b={b} T={T:5d} ema={ema}: linM={st.mean(x['lin_M'] for x in sub):.3f} "
              f"ARI={st.mean(x['km_ari'] for x in sub):.3f} R2D={st.mean(x['R2_D'] for x in sub):.3f} "
              f"linMs={[x['lin_M'] for x in sub]}", flush=True)


if __name__ == '__main__':
    main()
