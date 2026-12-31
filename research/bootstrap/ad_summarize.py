# -*- coding: utf-8 -*-
"""Summarize ad_results.json across seeds: milestone means and stds."""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / 'results/first_principles/ad_results.json'
SUM = Path(__file__).resolve().parents[2] / 'results/first_principles/ad_summary.json'

METRICS = ['lin_M', 'km_ari', 'R2_D', 'cka', 'cka8k', 'mean_shift8k', 'w_drift8k', 'coord_dist', 'mean_shift', 'scale_ratio',
           'center_cos_shift', 'center_shift_rel', 'compactness', 'w_drift', 'lam_eff', 'ema_eff', 'lr_eff', 'loss_main']


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['mech_name'], r['beta'], r['T'], json.dumps(r['params'], sort_keys=True))].append(r)
    out = []
    for (mk, b, T, pj), rs in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
        ms_steps = sorted(int(k) for k in rs[0]['milestones_dict'].keys())
        agg = {}
        for s in ms_steps:
            ks = str(s)
            agg[s] = {}
            for m in METRICS:
                vals = [x['milestones_dict'][ks][m] for x in rs if ks in x['milestones_dict'] and x['milestones_dict'][ks].get(m) is not None]
                if vals:
                    agg[s][m] = round(st.mean(vals), 4)
                    agg[s][m + '_std'] = round(st.pstdev(vals), 4) if len(vals) > 1 else 0.0
        entry = dict(mech_name=mk, beta=b, T=T, n_seeds=len(rs), seeds=[x['seed'] for x in rs],
                     params=rs[0]['params'], milestones=agg)
        out.append(entry)
    return out


def main():
    rows = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else []
    s = summarize(rows)
    SUM.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding='utf-8')
    for e in s:
        print(f"\n== {e['mech_name']} b={e['beta']} T={e['T']} n={e['n_seeds']} seeds={e['seeds']} params={ {k:v for k,v in e['params'].items() if k not in ('beta','world_seed')} }")
        for sk in sorted(e['milestones'], key=int):
            m = e['milestones'][sk]
            print(f"  s={int(sk):5d} linM={m.get('lin_M',0):.3f} ARI={m.get('km_ari',0):.3f} R2D={m.get('R2_D',0):.3f} "
                  f"CKA={m.get('cka')} cd={m.get('coord_dist')} csh={m.get('center_shift_rel')} "
                  f"cmp={m.get('compactness')} wdr={m.get('w_drift')} lam={m.get('lam_eff')}")


if __name__ == '__main__':
    main()
