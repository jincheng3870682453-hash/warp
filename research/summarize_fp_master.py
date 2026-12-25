"""Master summary of all label-free first-principles runs on the 36x-decoy world."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / 'results' / 'first_principles'


def load_rows(fn):
    p = DIR / fn
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding='utf-8'))


def main():
    files = [
        ('S1', 'fp_results_s4000.json'),
        ('S1X', 'fp_pauli_extreme.json'),
        ('S2', 'fp_stage2_s4000.json'),
        ('S3', 'fp_stage3_s4000.json'),
    ]
    rows = []
    for tag, fn in files:
        for r in load_rows(fn):
            r2 = dict(r)
            r2['batch'] = tag
            rows.append(r2)

    groups = defaultdict(list)
    for r in rows:
        groups[r['name']].append(r)

    summary = []
    for name, rs in groups.items():
        agg = {'name': name, 'n': len(rs), 'batch': rs[0]['batch']}
        for k in ['R2_S', 'R2_decoy', 'lin_M', 'knn_M', 'erank']:
            vals = [r.get(k, 0.0) for r in rs]
            agg[k] = round(float(np.mean(vals)), 4)
            agg[k + '_std'] = round(float(np.std(vals)), 4)
        summary.append(agg)
    summary.sort(key=lambda x: x['lin_M'] + 0.5 * x['R2_S'], reverse=True)
    (DIR / 'fp_master_summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f"{'config':28s} {'batch':5s} {'R2_S':>6s} {'linM':>6s} {'knnM':>6s} {'R2dec':>6s} {'erank':>6s}")
    for s in summary:
        print(f"{s['name']:28s} {s['batch']:5s} {s['R2_S']:6.3f} {s['lin_M']:6.3f} {s['knn_M']:6.3f} {s['R2_decoy']:6.3f} {s['erank']:6.1f}")

    top = summary[:36][::-1]
    fig, ax = plt.subplots(figsize=(12, 11))
    y = np.arange(len(top))
    ax.barh(y - 0.2, [s['R2_S'] for s in top], height=0.38, color='#2563eb', label='R2_S (true continuous skeleton)')
    ax.barh(y + 0.2, [s['lin_M'] for s in top], height=0.38, color='#dc2626', label='lin_M (8 hidden discrete modes, chance=0.125)')
    ax.axvline(0.125, color='#dc2626', ls='--', lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([s['name'] for s in top], fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel('Held-out score (ZERO labels in training)')
    ax.set_title('Label-free first-principles mechanisms in 36x-decoy noisy world')
    ax.legend(loc='lower right')
    ax.grid(axis='x', alpha=0.25)
    fig.tight_layout()
    fig.savefig(DIR / 'fp_master_top.png', dpi=150)
    print('Saved fp_master_summary.json and fp_master_top.png')


if __name__ == '__main__':
    main()
