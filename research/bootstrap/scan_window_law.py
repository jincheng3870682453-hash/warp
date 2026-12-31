# -*- coding: utf-8 -*-
"""
Grid scan for the optimal clean birth window W vs signal strength beta vs total training T.
Key questions:
1) Best window W* for each signal strength beta (metric: mean linM, P(linM>0.85) across 4 seeds, ARI, min per-mode recall).
2) Is W* an ABSOLUTE step count or a FRACTION of total steps? (test T_total = 2000 vs 4000 vs 8000)
3) Fit a simple empirical formula W*(beta) and validate on held-out betas.
Loss is always pure MSE + EMA, zero labels, zero contrastive, zero repulsion.
"""
import json
from pathlib import Path

import torch

from research.dynamics.mode_gate_phase_transition import build_gate_world
from research.bootstrap.nucleation_window_test import WindowPureJEPA

import os
OUT_JSON = Path(os.environ.get('JEPA_RESULTS_DIR', str(Path(__file__).resolve().parents[2] / 'results' / 'first_principles'))) / 'fp_window_law_scan.json'


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    rows = json.loads(OUT_JSON.read_text(encoding='utf-8')) if OUT_JSON.exists() else []
    done = {(r['beta'], r['T'], r['win'], r['seed']) for r in rows}

    configs = []
    # Main grid at T=4000
    for beta in [0.015, 0.02, 0.03, 0.05, 0.1]:
        for win in [50, 100, 150, 200, 300, 400, 500, 700, 1000]:
            configs.append((beta, 4000, win))
    # Scale-dependence test at T=2000 and T=8000 (does W* stay fixed in steps or scale with T?)
    for beta in [0.02, 0.05, 0.1]:
        for T in [2000, 8000]:
            for win in [50, 100, 200, 400, 800]:
                configs.append((beta, T, win))
    # Held-out intermediate betas to validate formula W*(beta)
    for beta in [0.025, 0.07]:
        for win in [100, 150, 200, 300, 400, 500]:
            configs.append((beta, 4000, win))

    print(f'{len(configs)} (beta, T, W) settings x 4 seeds = {len(configs) * 4} runs', flush=True)
    grp_cache = {}
    for idx, (beta, T, win) in enumerate(configs):
        if (beta, T) not in grp_cache:
            w = build_gate_world('cuda', beta=beta)
            grp_cache[(beta, T)] = WindowPureJEPA(w, win_steps=win, ctx=1, lag=4, hor=4, ema=0.99)
        grp = grp_cache[(beta, T)]
        grp.win_buf.fill_(win)
        grp.name = f'b{beta}_T{T}_w{win}'
        for seed in [0, 1, 2, 3]:
            if (beta, T, win, seed) in done:
                continue
            r = grp.run_job(T, seed)
            rows.append(dict(beta=beta, T=T, win=win, ratio=round(win / T, 5), seed=seed,
                             lin_M=r['lin_M'], n_carved=r['n_carved'], km_ari=r['km_ari'],
                             recalls=r['recalls'], min_recall=min(r['recalls']), R2_D=r['R2_D'], sec=r['sec']))
            done.add((beta, T, win, seed))
            tmp = OUT_JSON.with_suffix('.tmp')
            tmp.write_text(json.dumps(rows, indent=2), encoding='utf-8')
            tmp.replace(OUT_JSON)
        # summarize this setting after 4 seeds
        sub = [x for x in rows if x['beta'] == beta and x['T'] == T and x['win'] == win]
        ml = sum(x['lin_M'] for x in sub) / len(sub)
        ps = sum(1 for x in sub if x['lin_M'] > 0.85) / len(sub)
        ma = sum(x['km_ari'] for x in sub) / len(sub)
        print(f"[{idx + 1}/{len(configs)}] beta={beta:<5} T={T:<4} W={win:<4} ({win/T:5.1%}) -> "
              f"mean linM={ml:.3f} P(>0.85)={ps:.2f} ARI={ma:.3f} lms={[round(x['lin_M'],2) for x in sub]}", flush=True)


if __name__ == '__main__':
    main()
