"""Aggregate boundary-probe runs and render a clean mechanism-discovery figure."""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / 'results' / 'first_principles'


def main():
    rows = json.loads((OUT / 'fp_boundary_probes.json').read_text(encoding='utf-8'))
    g = defaultdict(list)
    for r in rows:
        g[r['name']].append(r)
    summary = []
    for name, rs in g.items():
        rec = dict(name=name, n=len(rs))
        for k in ('R2_S', 'lin_M', 'R2_D', 'N_leak', 'erank', 'z_std'):
            rec[k] = round(float(np.mean([x[k] for x in rs])), 4)
            rec[k + '_std'] = round(float(np.std([x[k] for x in rs])), 4)
        summary.append(rec)
    summary.sort(key=lambda x: x['lin_M'], reverse=True)
    (OUT / 'fp_boundary_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f"{'name':24s} {'R2_S':>6s} {'linM':>6s} {'R2_D':>6s} {'N_leak':>6s} {'erank':>6s} {'z_std':>8s}")
    for r in summary:
        print(f"{r['name']:24s} {r['R2_S']:6.3f} {r['lin_M']:6.3f} {r['R2_D']:6.3f} "
              f"{r['N_leak']:6.3f} {r['erank']:6.1f} {r['z_std']:8.2f}")

    fam_color = {'A': '#7c3aed', 'B': '#dc2626', 'C': '#0891b2', 'D': '#ea580c', 'E': '#2563eb'}
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8))
    ax = axes[0]
    for r in summary:
        col = fam_color.get(r['name'][0], 'gray')
        ax.scatter(r['R2_D'], r['lin_M'], s=95, color=col, alpha=0.85, edgecolors='k', linewidths=0.5)
        ax.annotate(r['name'].split('_', 1)[1] if '_' in r['name'] else r['name'],
                    (r['R2_D'], r['lin_M']), xytext=(4, 4), textcoords='offset points', fontsize=7.5)
    ax.axhline(0.202, color='gray', ls=':', lw=1.2, label='Untrained random encoder linM = 0.202')
    ax.axhline(0.125, color='k', ls='--', lw=1.0, label='Chance (8 modes) = 0.125')
    ax.set_xlabel('Decoy (loudspeaker ORDER) linear R2  -> lower = less decoy-driven')
    ax.set_ylabel('Hidden discrete mode linear accuracy (lin_M)')
    ax.set_title('Boundary probes: discovering hidden order vs clinging to loud decoy order')
    ax.legend(loc='best', fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    for r in summary:
        col = fam_color.get(r['name'][0], 'gray')
        ax.scatter(r['R2_S'], r['lin_M'], s=95, color=col, alpha=0.85, edgecolors='k', linewidths=0.5)
    ax.axhline(0.202, color='gray', ls=':', lw=1.2, label='Untrained random baseline linM')
    ax.axhline(0.125, color='k', ls='--', lw=1.0, label='Chance')
    ax.axvline(0.363, color='gray', ls=':', lw=1.2, label='Untrained random baseline R2_S')
    ax.set_xlabel('Continuous hidden skeleton R2_S (higher = true physics recovered)')
    ax.set_ylabel('Hidden discrete mode linear accuracy (lin_M)')
    ax.set_title('True causal skeleton vs discrete mode crystallization')
    ax.legend(loc='best', fontsize=8)
    ax.grid(alpha=0.25)

    # family legend patches
    from matplotlib.patches import Patch
    labels = {'A': 'A: Orthogonal/conservative pred', 'B': 'B: True stop-grad (no EMA)',
              'C': 'C: Frozen random target', 'D': 'D: Low-rank linear pred',
              'E': 'E: Time-arrow blind / multi-scale'}
    fam_key_by_label = {'A': 'A', 'B': 'B', 'C': 'C', 'D': 'D', 'E': 'E'}
    fig.legend(handles=[Patch(color=fam_color[fam_key_by_label[k]], label=labels[k]) for k in labels],
               loc='lower center', ncol=5, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(OUT / 'fp_boundary_probes.png', dpi=150)
    print('saved', OUT / 'fp_boundary_probes.png')


if __name__ == '__main__':
    main()
