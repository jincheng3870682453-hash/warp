"""Aggregate first-principles label-free experiments and render phase diagrams."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'results' / 'first_principles'


def phase_label(r):
    if r['R2_S'] < 0.12 and r['lin_M'] < 0.2:
        return 'collapsed'
    if r['R2_S'] < 0.35 and r['R2_decoy'] > 0.85:
        return 'decoy_hijacked'
    if r['lin_M'] >= 0.65 and r['R2_S'] >= 0.6:
        return 'crystal_signal'
    if r['R2_S'] >= 0.6:
        return 'fluid_signal'
    return 'partial'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', default=str(OUT_DIR / 'fp_results_s4000.json'))
    ap.add_argument('--tag', default='s4000')
    args = ap.parse_args()

    rows = json.loads(Path(args.inp).read_text(encoding='utf-8'))
    groups = defaultdict(list)
    for r in rows:
        groups[r['name']].append(r)

    summary = []
    for name, rs in groups.items():
        agg = {'name': name, 'n_seeds': len(rs)}
        for k in ['R2_S', 'R2_decoy', 'R2_mode', 'lin_M', 'knn_M', 'erank', 'dyn_R2', 'pd_cv', 'z_std']:
            vals = [r[k] for r in rs]
            agg[k] = round(float(np.mean(vals)), 4)
            agg[k + '_std'] = round(float(np.std(vals)), 4)
        for j in range(3):
            agg[f'r2_osc{j}'] = round(float(np.mean([r['r2_osc'][j] for r in rs])), 3)
        r0 = dict(rs[0])
        r0['R2_S'], r0['lin_M'], r0['R2_decoy'] = agg['R2_S'], agg['lin_M'], agg['R2_decoy']
        agg['phase'] = phase_label(r0)
        summary.append(agg)

    summary.sort(key=lambda x: (x['lin_M'] + x['R2_S']), reverse=True)
    out_json = OUT_DIR / f'fp_summary_{args.tag}.json'
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f"{'config':30s} {'R2_S':>6s} {'osc0/1/2':>18s} {'lin_M':>6s} {'knnM':>6s} {'R2dec':>6s} {'erank':>6s} {'phase'}")
    for s in summary:
        oscs = f"{s['r2_osc0']:.2f}/{s['r2_osc1']:.2f}/{s['r2_osc2']:.2f}"
        print(f"{s['name']:30s} {s['R2_S']:6.3f} {oscs:>18s} {s['lin_M']:6.3f} {s['knn_M']:6.3f} "
              f"{s['R2_decoy']:6.3f} {s['erank']:6.1f} {s['phase']}")

    # Figure: two panels -> bar chart + phase plane (R2_S vs lin_M, bubble color=R2_decoy)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 8), gridspec_kw={'width_ratios': [1.35, 1]})
    labels = [s['name'] for s in summary][::-1]
    r2s = [s['R2_S'] for s in summary][::-1]
    linm = [s['lin_M'] for s in summary][::-1]
    y = np.arange(len(labels))
    ax1.barh(y - 0.2, r2s, height=0.38, color='#2563eb', label='True skeleton R2_S (6D)')
    ax1.barh(y + 0.2, linm, height=0.38, color='#dc2626', label='Hidden 8-mode linear acc (chance=0.125)')
    ax1.axvline(0.125, color='#dc2626', ls='--', lw=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.5)
    ax1.set_xlim(0, 1.05)
    ax1.set_xlabel('Score (higher is better, zero labels in training)')
    ax1.set_title(f'Label-free mechanisms in 36x-decoy noisy world ({args.tag})')
    ax1.legend(loc='lower right', fontsize=8)
    ax1.grid(axis='x', alpha=0.25)

    for s in summary:
        col = plt.cm.coolwarm(s['R2_decoy'])
        ax2.scatter(s['R2_S'], s['lin_M'], s=70, c=[col], edgecolors='k', linewidths=0.5, zorder=3)
        short = s['name'].split('_', 1)[0] + '_' + s['name'].split('_')[1][:6]
        ax2.annotate(short, (s['R2_S'], s['lin_M']), fontsize=6.5, xytext=(3, 3), textcoords='offset points')
    ax2.axvline(0.12, color='gray', ls='--', lw=0.8)
    ax2.axhline(0.125, color='gray', ls='--', lw=0.8)
    ax2.set_xlabel('R2_S: true hidden skeleton recovery (linear, held-out)')
    ax2.set_ylabel('lin_M: hidden 8-mode linear readout accuracy')
    ax2.set_title('Phase plane (red bubble = hijacked by decoy R2_decoy~1)')
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / f'fp_phase_{args.tag}.png', dpi=150)
    print(f'Saved {out_json} and fp_phase_{args.tag}.png')


if __name__ == '__main__':
    main()
