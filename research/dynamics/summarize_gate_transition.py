"""Summarize double-gate phase transition results and render phase diagram."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / 'results/first_principles'


def main():
    rows = json.loads((OUT / 'fp_mode_gate_transition.json').read_text(encoding='utf-8'))
    g = defaultdict(list)
    for r in rows:
        g[r['name']].append(r)
    summ = []
    for name, rs in g.items():
        d = {'name': name, 'n': len(rs), 'arm': rs[0]['arm']}
        for k in ('G1', 'lin_M', 'n_carved', 'km_ari', 'sinX', 'cosX', 'vel', 'R2_D', 'erank'):
            d[k] = round(float(np.mean([x[k] for x in rs])), 4)
            d[k + '_std'] = round(float(np.std([x[k] for x in rs])), 4)
        summ.append(d)

    g1s = [d for d in summ if d['arm'] == 'gate1_beta']
    g1s.sort(key=lambda x: x['G1'])
    print('=== ARM 1: Gate 1 (single-frame perceptual visibility) sweep, Gate 2 fixed ===')
    for d in g1s:
        print(f"{d['name']:24s} G1={d['G1']:.3f} -> linM={d['lin_M']:.3f}±{d['lin_M_std']:.3f} "
              f"carved={d['n_carved']:.2f} ARI={d['km_ari']:.3f} sinX={d['sinX']:.3f} vel={d['vel']:.3f} D={d['R2_D']:.3f}")

    print('\n=== ARM 2/3: other arms ===')
    for d in sorted(summ, key=lambda x: x['name']):
        if d['arm'] != 'gate1_beta':
            print(f"{d['name']:26s} G1={d['G1']:.3f} linM={d['lin_M']:.3f}±{d['lin_M_std']:.3f} "
                  f"carved={d['n_carved']:.2f} ARI={d['km_ari']:.3f} sinX={d['sinX']:.3f} vel={d['vel']:.3f} D={d['R2_D']:.3f}")

    (OUT / 'fp_mode_gate_transition_summary.json').write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding='utf-8')

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    gx = [d['G1'] for d in g1s]
    gy = [d['lin_M'] for d in g1s]
    gstd = [d['lin_M_std'] for d in g1s]
    axes[0].errorbar(gx, gy, yerr=gstd, fmt='o-', color='#2563eb', lw=2, capsize=4, label='Pure JEPA learned lin_M')
    axes[0].plot([0.1, 1.0], [0.1, 1.0], ':', color='gray', label='Oracle single-frame G1 (upper ceiling ref)')
    axes[0].axhline(0.125, color='r', ls='--', label='Chance (0.125)')
    axes[0].set_xlabel('Gate 1: single-frame visibility of hidden mode M (zero labels in training)')
    axes[0].set_ylabel('JEPA latent lin_M (discovered discrete modes)')
    axes[0].set_title('Gate 1 (perception): open visibility -> spontaneous mode nucleation?')
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.25)

    axes[1].errorbar(gx, [d['km_ari'] for d in g1s], fmt='s-', color='#16a34a', lw=2, label='KMeans(8) ARI with true M')
    axes[1].errorbar(gx, [d['n_carved'] for d in g1s], fmt='^-', color='#9333ea', lw=1.5, label='Modes carved out (recall>0.45)')
    axes[1].set_xlabel('Gate 1 visibility')
    axes[1].set_title('Is it genuine clustering or partial carving?')
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.25)

    axes[2].errorbar(gx, [d['R2_D'] for d in g1s], fmt='o-', color='#64748b', label='Decoy R2_D (36x loud noise rule)')
    axes[2].errorbar(gx, [d['sinX'] for d in g1s], fmt='^-', color='#dc2626', label='sin(position) R2')
    axes[2].errorbar(gx, [d['vel'] for d in g1s], fmt='v-', color='#0284c7', label='velocity R2')
    axes[2].set_xlabel('Gate 1 visibility')
    axes[2].set_title('What happens to continuous state & decoy?')
    axes[2].legend(fontsize=8); axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT / 'fp_mode_gate_transition.png', dpi=150)
    print('saved figure')


if __name__ == '__main__':
    main()
