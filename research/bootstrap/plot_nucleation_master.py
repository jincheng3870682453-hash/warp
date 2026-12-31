import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.dynamics.mode_gate_phase_transition import build_gate_world
from research.bootstrap.nucleation_window_test import WindowPureJEPA

plt.rcParams['font.size'] = 10
fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))

# Panel A: measured online & teacher traces
ax = axes[0, 0]
steps = list(range(0, 4001, 200))
tr = json.load(open('results/first_principles/fp_traces_real.json'))
ax.plot(steps, tr['ignited_ctx4'][0], '-o', ms=3, color='#16a34a', label='Ignited: online student Z')
ax.plot(steps, tr['ignited_ctx4'][1], '--', color='#15803d', lw=2, label='Ignited: EMA teacher (lags & follows)')
ax.plot(steps, tr['exting'][0], '-s', ms=3, color='#dc2626', label='Extinguished: online student Z')
ax.plot(steps, tr['slow'][0], '-', color='#2563eb', lw=2, label='Slow ignition: survives dip, then snowballs')
ax.axhline(0.125, color='gray', ls=':', label='Chance level (0.125)')
ax.axvspan(0, 200, color='#fef08a', alpha=0.5, label='Critical 0-200 step window')
ax.set_xlim(0, 4000); ax.set_ylim(0, 1.05)
ax.set_xlabel('Training step (pure MSE prediction + EMA, zero labels)')
ax.set_ylabel('Hidden-mode recognition accuracy')
ax.set_title('A. Self-bootstrap nucleation: first 200 steps decide survival')
ax.legend(fontsize=8, loc='center right'); ax.grid(alpha=0.25)

# Panel B: window length sweep
ax = axes[0, 1]
dual = json.load(open('results/first_principles/fp_window_dual_eval.json'))
for beta, col in [(0.05, '#2563eb'), (0.1, '#16a34a')]:
    sub = sorted([d for d in dual if d['beta'] == beta], key=lambda x: x['win'])
    mf = [np.mean(d['linM_full']) for d in sub]
    sf = [np.std(d['linM_full']) for d in sub]
    ax.errorbar(range(len(mf)), mf, yerr=sf, fmt='-o', color=col, lw=2.5, capsize=4, label=f'Signal strength beta={beta}')
ax.axhline(0.125, color='gray', ls=':', label='Chance (0.125)')
ax.set_xticks(range(5))
ax.set_xticklabels(['0\n(full decoy\nall along)', '200\n(5% clean)', '500\n(12% clean)', '1000\n(25% clean)', '4000\n(greenhouse:/nnever see decoy)'], fontsize=8.5)
ax.set_ylim(0, 1.05)
ax.set_ylabel('Mode accuracy under FULL decoy at test time')
ax.set_title('B. Only a 200-step clean birth window (5%) triggers crystal\nthat survives 3,800 steps of full decoy')
ax.legend(loc='lower left', fontsize=8.5); ax.grid(alpha=0.25)

# Panel C: Greenhouse vs Co-adapted
ax = axes[1, 0]
b01 = [d for d in dual if d['beta'] == 0.1]
clean_v = [np.mean([d for d in b01 if d['win'] == w][0]['linM_clean']) for w in [0, 200, 4000]]
full_v = [np.mean([d for d in b01 if d['win'] == w][0]['linM_full']) for w in [0, 200, 4000]]
x = np.arange(3); wdt = 0.33
ax.bar(x - wdt/2, clean_v, wdt, label='Tested WITHOUT decoy (clean input)', color='#93c5fd', edgecolor='k')
ax.bar(x + wdt/2, full_v, wdt, label='Tested WITH full decoy (loud noise)', color='#1d4ed8', edgecolor='k')
for i, (c, f) in enumerate(zip(clean_v, full_v)):
    ax.text(i - wdt/2, c + 0.02, f'{c:.2f}', ha='center', fontweight='bold')
    ax.text(i + wdt/2, f + 0.02, f'{f:.2f}', ha='center', fontweight='bold', color='#1e3a8a')
ax.axhline(0.125, color='gray', ls=':')
ax.set_xticks(x)
ax.set_xticklabels(['win=0\n(no birth window)', 'win=200\n(birth + tempering)', 'win=4000\n(greenhouse only)'], fontsize=9)
ax.set_ylim(0, 1.12)
ax.set_ylabel('Hidden-mode accuracy')
ax.set_title('C. Why BOTH phases matter: greenhouse crystals shatter\nwhen decoy appears; tempered crystals are immune')
ax.legend(loc='upper left', fontsize=8.5)

# Panel D: PCA of trained model representation (labels only for coloring)
ax = axes[1, 1]
w = build_gate_world('cuda', beta=0.1)
grp = WindowPureJEPA(w, win_steps=200, ctx=1, lag=4, hor=4, ema=0.99)
grp.win_buf.fill_(200)
grp.name = 'plot_pca'
grp.run_job(4000, 2)
N = 3000
pos = torch.linspace(55000, 62000, N, device='cuda').long()
with torch.no_grad():
    xin = w['base_x'][pos] + w['eps'][pos] + w['spikes'][pos]
    Z = grp.enc(xin).float()
Zc = Z - Z.mean(0, keepdim=True)
U, S, Vt = torch.linalg.svd(Zc, full_matrices=False)
P = (Zc @ Vt[:2].T).cpu().numpy()
M = w['M'][pos].cpu().numpy()
cmap = plt.get_cmap('tab10')
for m in range(8):
    mask = M == m
    ax.scatter(P[mask, 0], P[mask, 1], s=5, alpha=0.55, color=cmap(m), label=f'Mode {m}')
ax.set_title('D. Internal space after 4,000 pure-prediction steps (with decoy)\n(colors = true hidden modes, used ONLY to color points)')
ax.set_xlabel('Principal component 1'); ax.set_ylabel('Principal component 2')
ax.legend(ncol=2, fontsize=8, markerscale=2)

fig.tight_layout()
fig.savefig('results/first_principles/fp_bootstrap_nucleation_master.png', dpi=150)
print('saved figure ok')
