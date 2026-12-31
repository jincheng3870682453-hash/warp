"""Summarize clean action-physics v2 results and render mechanism figure."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parents[2] / 'results/first_principles'


def main():
    rows = json.loads((OUT_DIR / 'fp_action_physics_v2.json').read_text(encoding='utf-8'))
    g = defaultdict(list)
    for r in rows:
        g[r['name']].append(r)

    summary = []
    for name, rs in g.items():
        d = {'name': name, 'n': len(rs)}
        for k in ('R2_S', 'R2_D', 'lin_M', 'n_carved', 'gain_shuf', 'gain_zero', 'cf_cos', 'cf_norm_ratio', 'erank'):
            d[k] = round(float(np.mean([x[k] for x in rs])), 4)
            d[k + '_std'] = round(float(np.std([x[k] for x in rs])), 4)
        summary.append(d)
    summary.sort(key=lambda x: x['cf_cos'], reverse=True)

    print(f"{'name':30s} {'n':>2s} {'S':>6s} {'D':>6s} {'linM':>6s} {'carv':>4s} {'gShuf':>7s} {'gZero':>7s} {'cfCos':>7s} {'cfRat':>6s} {'er':>5s}")
    for d in summary:
        print(f"{d['name']:30s} {d['n']:2d} {d['R2_S']:6.3f} {d['R2_D']:6.3f} {d['lin_M']:6.3f} {d['n_carved']:4.1f} "
              f"{d['gain_shuf']:+7.4f} {d['gain_zero']:+7.4f} {d['cf_cos']:+7.3f} {d['cf_norm_ratio']:6.2f} {d['erank']:5.1f}")

    (OUT_DIR / 'fp_action_physics_v2_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    # Plot top configs by cf_cos
    show = summary[:16]
    names = [s['name'].replace('_', ' ') for s in show][::-1]
    y = np.arange(len(show))
    fig, axes = plt.subplots(1, 3, figsize=(17, 7), sharey=True)

    axes[0].barh(y, [s['cf_cos'] for s in show][::-1], color='#2563eb', alpha=0.85)
    axes[0].axvline(0, color='k', lw=0.8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=9)
    axes[0].set_title('Counterfactual action direction cosine\n(cfCos: higher = truly understands action effects)')
    axes[0].grid(axis='x', alpha=0.25)

    axes[1].barh(y, [s['gain_shuf'] for s in show][::-1], color='#16a34a', alpha=0.85)
    axes[1].axvline(0, color='k', lw=0.8)
    axes[1].set_title('True action vs shuffled action loss gain\n(gShuf: >0 means predictor uses action info)')
    axes[1].grid(axis='x', alpha=0.25)

    x_pos = np.arange(len(show))
    s_vals = [s['R2_S'] for s in show][::-1]
    d_vals = [s['R2_D'] for s in show][::-1]
    axes[2].plot(s_vals, y, 'o-', color='#dc2626', label='True controllable skeleton R2_S')
    axes[2].plot(d_vals, y, 's--', color='#64748b', label='Loud decoy R2_D')
    axes[2].set_xlim(-0.05, 1.05)
    axes[2].set_title('What does the latent code encode?')
    axes[2].legend(loc='lower right', fontsize=8)
    axes[2].grid(axis='x', alpha=0.25)

    fig.suptitle('Clean Physics Action JEPA Boundary (RK4 coupled pendulums, zero labels, zero repulsion)', fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fp_action_physics_v2.png', dpi=150)
    print('saved figure:', OUT_DIR / 'fp_action_physics_v2.png')


if __name__ == '__main__':
    main()
