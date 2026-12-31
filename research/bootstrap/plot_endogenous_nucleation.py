# -*- coding: utf-8 -*-
"""Plot endogenous nucleation via slow EMA teacher inertia (decoy always ON, pure MSE + EMA)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2] / 'results/first_principles'
scan = json.loads((ROOT / 'fp_intrinsic_nucleation_scan.json').read_text(encoding='utf-8'))
follow = json.loads((ROOT / 'fp_slow_teacher_followup.json').read_text(encoding='utf-8'))
ctrl = json.loads((ROOT / 'fp_frozen_teacher_control.json').read_text(encoding='utf-8'))

plt.rcParams['font.family'] = 'DejaVu Sans'
fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))

# Panel A: sharp EMA phase boundary (teacher decay rate 1-EMA on log-x; further right = slower teacher)
ax = axes[0, 0]
ema_t4 = [0.85, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]
y_t4 = []
for e in ema_t4:
    sub = [r['lin_M'] for r in scan if r['beta'] == 0.05 and r['ctx'] == 1 and r['hor'] == 4 and abs(r['ema'] - e) < 1e-6]
    y_t4.append(np.mean(sub))
ema_t16 = [0.999, 0.9993, 0.9995, 0.9997, 0.99985, 0.9999]
y_t16 = []
for e in ema_t16:
    sub = [r['lin_M'] for r in follow if r['beta'] == 0.05 and abs(r['ema'] - e) < 1e-7 and r['T'] == 16000]
    y_t16.append(np.mean(sub))
ax.plot([1 - e for e in ema_t4], y_t4, 'o-', color='#d62728', lw=2, label='T=4000 steps')
ax.plot([1 - e for e in ema_t16], y_t16, 's-', color='#1f77b4', lw=2, label='T=16000 steps')
ax.axhline(0.125, color='gray', ls=':', lw=1, label='Chance = 0.125')
ax.axvspan(5e-3, 0.2, color='red', alpha=0.06)
ax.text(3e-2, 0.82, 'Dead zone\n(teacher too fast,\nlock-in on decoy)', fontsize=8, color='#b22222', ha='center')
ax.text(3.5e-4, 0.88, 'Endogenous ignition zone\n(decoy 100% ON,\npure MSE + EMA)', fontsize=8, color='#1f77b4', ha='center')
ax.set_xscale('log')
ax.set_xlim(0.2, 5e-5)
ax.set_xlabel('Teacher update rate (1 - EMA), log scale: RIGHT = slower teacher (more inertia)')
ax.set_ylabel('Mode linear readout linM (beta=0.05, hor=4)')
ax.set_ylim(0.05, 1.05)
ax.set_title('A. Sharp inertia phase boundary (hor=2..192 all fail at EMA<=0.995)', fontsize=10)
ax.legend(fontsize=8, loc='center left')
ax.grid(alpha=0.25, which='both')

# Panel B: frozen teacher vs fast teacher vs slow moving teacher (beta=0.1)
ax = axes[0, 1]
labels = ['Fast EMA=0.99\n(early grid)', 'Frozen EMA=1.0\n(never moves)', 'Slow EMA=0.9995\n(drifts slowly)']
# get fast ema=0.99 from scan? scan has ema 0.99 for hor=4? check: grid ema list has 0.99 at hor=4 -> yes config [4,0.99]
fast_sub = [r for r in scan if r['beta'] == 0.05 and r['ctx'] == 1 and r['hor'] == 4 and abs(r['ema'] - 0.99) < 1e-6]
# use beta=0.05 comparison (cleanest matched across all 3 arms from our runs):
# frozen beta=0.05 ctrl vs slow beta=0.05 ema=0.9995 T=32000, fast beta=0.05 ema=0.99 hor=4 T=4000
lin_vals = [np.mean([r['lin_M'] for r in fast_sub]),
            np.mean([r['lin_M'] for r in ctrl if r['beta'] == 0.05 and r['ema'] == 1.0]),
            np.mean([r['lin_M'] for r in ctrl if r['beta'] == 0.05 and r['ema'] == 0.9995])]
ari_vals = [np.mean([r['km_ari'] for r in fast_sub]),
            np.mean([r['km_ari'] for r in ctrl if r['beta'] == 0.05 and r['ema'] == 1.0]),
            np.mean([r['km_ari'] for r in ctrl if r['beta'] == 0.05 and r['ema'] == 0.9995])]
x = np.arange(3)
w = 0.34
b1 = ax.bar(x - w/2, lin_vals, w, color='#1f77b4', label='Mode linear readout (linM)')
b2 = ax.bar(x + w/2, ari_vals, w, color='#d62728', label='Cluster purity (KMeans ARI)')
for bars in [b1, b2]:
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02, f'{b.get_height():.2f}', ha='center', fontsize=9)
ax.axhline(0.125, color='gray', ls=':', lw=1)
ax.set_xticks(x, labels, fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_ylabel('Score')
ax.set_title('B. Frozen target stays fluid (ARI=0); slow drift crystallizes', fontsize=10)
ax.legend(fontsize=8, loc='upper left')

# Panel C: two-stage incubation -> crystallization curves (linM & ARI over training steps)
ax = axes[1, 0]
# pick from follow: beta=0.05 ema=0.999 seed=0 T=16000, beta=0.1 ema=0.9995 seed=1 T=16000
series = [
    (next(r for r in follow if r['beta'] == 0.05 and r['ema'] == 0.999 and r['T'] == 16000 and r['seed'] == 0), 'b=0.05, EMA=0.999', '#1f77b4'),
    (next(r for r in follow if r['beta'] == 0.1 and r['ema'] == 0.9995 and r['T'] == 16000 and r['seed'] == 1), 'b=0.10, EMA=0.9995', '#d62728'),
]
for rec, lab, col in series:
    tr = rec['trace']
    steps = sorted(int(k) for k in tr.keys())
    lm = [tr[str(s)][0] for s in steps]
    ar = [tr[str(s)][1] for s in steps]
    ax.plot(steps, lm, '-o', ms=3.5, color=col, label=f'{lab} linM')
    ax.plot(steps, ar, '--s', ms=3.5, color=col, alpha=0.75, label=f'{lab} ARI')
ax.axhline(0.125, color='gray', ls=':', lw=1)
ax.set_xlabel('Training steps (decoy ON at full power from step 0)')
ax.set_ylabel('Score')
ax.set_title('C. Two-stage growth: fluid incubation (ARI=0), then sudden crystal jump', fontsize=10)
ax.set_ylim(0, 1.25)
ax.legend(fontsize=7.5, loc='upper left', ncol=2)
ax.grid(alpha=0.25)

# Panel D: beta dependence of endogenous ignition at EMA=0.999 and EMA=0.9995 (T=16000)
ax = axes[1, 1]
bs = [0.02, 0.03, 0.05, 0.07, 0.1]
m999 = [np.mean([r['lin_M'] for r in follow if r['beta'] == b and abs(r['ema'] - 0.999) < 1e-7 and r['T'] == 16000]) for b in bs]
m9995 = [np.mean([r['lin_M'] for r in follow if r['beta'] == b and abs(r['ema'] - 0.9995) < 1e-7 and r['T'] == 16000]) for b in bs]
ari9995 = [np.mean([r['km_ari'] for r in follow if r['beta'] == b and abs(r['ema'] - 0.9995) < 1e-7 and r['T'] == 16000]) for b in bs]
x = np.arange(len(bs))
b1 = ax.bar(x - 0.25, m999, 0.25, color='#1f77b4', label='EMA=0.999 linM')
b2 = ax.bar(x, m9995, 0.25, color='#ff7f0e', label='EMA=0.9995 linM')
b3 = ax.bar(x + 0.25, ari9995, 0.25, color='#d62728', alpha=0.85, label='EMA=0.9995 ARI')
ax.axhline(0.12, color='gray', ls='--', lw=1.2, label='Normal EMA=0.99 ceiling (0.12)')
ax.set_xticks(x, [str(b) for b in bs])
ax.set_xlabel('Mode signal strength beta')
ax.set_ylim(0, 1.08)
ax.set_ylabel('Score (T=16000, 4 seeds mean)')
ax.set_title('D. Endogenous ignition across beta (decoy 100% ON, T=16k)', fontsize=10)
ax.legend(fontsize=7.5, loc='upper left')
ax.grid(alpha=0.2, axis='y')

fig.tight_layout()
fig.savefig(ROOT / 'fp_endogenous_nucleation.png', dpi=140)
print('Saved fp_endogenous_nucleation.png')
print('Panel D data:', list(zip(bs, [round(v,3) for v in m999], [round(v,3) for v in m9995], [round(v,3) for v in ari9995])))
