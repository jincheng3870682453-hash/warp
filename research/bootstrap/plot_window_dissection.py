import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d = json.load(open('results/first_principles/fp_window_dissection.json'))
fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))

styles = {
    'b0.05_win0_s0': ('#dc2626', '-', 'No window (decoy from step 0), beta=0.05'),
    'b0.05_win200_s0': ('#16a34a', '-', '200-step clean window (win=200), beta=0.05'),
    'b0.1_win200_s0': ('#2563eb', '-', '200-step clean window (win=200), beta=0.1'),
}

# A: Online Z vs EMA teacher for beta=0.05
ax = axes[0, 0]
for k in ['b0.05_win0_s0', 'b0.05_win200_s0']:
    r = d[k]; steps = [x['step'] for x in r]
    col, ls, lab = styles[k]
    ax.plot(steps, [x['linM'] for x in r], color=col, lw=2.4, label=lab + ' — online Z')
    ax.plot(steps, [x['linM_target'] for x in r], color=col, lw=1.6, ls='--', alpha=0.75, label=lab + ' — EMA teacher')
r = d['b0.1_win200_s0']; ax.plot([x['step'] for x in r], [x['linM'] for x in r], color='#2563eb', lw=2.4, label=styles['b0.1_win200_s0'][2] + ' — online Z')
ax.axvline(200, color='k', ls=':', lw=1.5); ax.text(205, 0.15, 'Decoy returns at step 200', fontsize=9)
ax.axhline(0.125, color='gray', ls=':')
ax.set_xlim(0, 600); ax.set_ylim(0, 1.03)
ax.set_xlabel('Training step'); ax.set_ylabel('Mode recognition accuracy')
ax.set_title('A. Student leads teacher inside window; after decoy returns,\nteacher becomes the anchor and both rise together')
ax.legend(fontsize=8, loc='lower right'); ax.grid(alpha=0.25)

# B: Predictor output mode info vs decoy encoding (R2_D)
ax = axes[0, 1]
for k, (col, ls, lab) in styles.items():
    r = d[k]; steps = [x['step'] for x in r]
    ax.plot(steps, [x['linM_pred_out'] for x in r], color=col, lw=2.2, label='Predictor output mode info: ' + lab)
    ax.plot(steps, [x['R2_D'] for x in r], color=col, lw=1.6, ls=':', alpha=0.9, label='Decoy R2 in Z: ' + lab)
ax.axvline(200, color='k', ls=':', lw=1.5)
ax.axhline(0.125, color='gray', ls=':')
ax.set_xlim(0, 600); ax.set_ylim(0, 1.03)
ax.set_xlabel('Training step'); ax.set_ylabel('Score')
ax.set_title('B. With decoy (red dotted): decoy R2 jumps to 0.98 within 25 steps\nand freezes the system. After step 200, decoy R2 recovers while mode info grows')
ax.legend(fontsize=7.5, loc='center right'); ax.grid(alpha=0.25)

# C: Normalized prediction MSE on mode-switching vs non-switching samples
ax = axes[1, 0]
for k, (col, ls, lab) in styles.items():
    r = d[k]; steps = [x['step'] for x in r]
    ax.plot(steps, [x['mse_stay_norm'] for x in r], color=col, lw=2.3, label=f'MSE (no switch): {lab}')
    ax.plot(steps, [x['mse_switch_norm'] for x in r], color=col, lw=1.6, ls='--', alpha=0.85, label=f'MSE (mode switch): {lab}')
ax.axvline(200, color='k', ls=':', lw=1.5)
ax.set_xlim(0, 600); ax.set_yscale('log')
ax.set_xlabel('Training step'); ax.set_ylabel('Normalized prediction MSE (log scale)')
ax.set_title('C. Loud decoy crushes prediction error to ~0.01 in 100 steps ("I already understand everything" illusion);\nclean window keeps real prediction error high until modes are learned')
ax.legend(fontsize=7.5, loc='upper right'); ax.grid(alpha=0.25, which='both')

# D: Per-mode recall heatmap over time for b0.1_win200_s0
ax = axes[1, 1]
r = d['b0.1_win200_s0']
mat = np.array([x['recalls'] for x in r])  # (time, 8)
im = ax.imshow(mat.T, aspect='auto', origin='lower', cmap='viridis', vmin=0, vmax=1,
               extent=[-12.5, 600 + 12.5, -0.5, 7.5])
ax.axvline(200, color='white', ls='--', lw=2)
ax.text(205, 6.7, 'Decoy returns', color='white', fontweight='bold')
ax.set_yticks(range(8)); ax.set_yticklabels([f'Mode {m} (bias {-0.42+0.12*m:+.2f})' for m in range(8)], fontsize=9)
ax.set_xlabel('Training step'); ax.set_ylabel('Hidden mode')
ax.set_title('D. Order of conquest: extreme-speed modes learned in first 25-50 steps;\nmiddle modes (closest to mean speed) carved last')
fig.colorbar(im, ax=ax, label='Recall accuracy')

fig.tight_layout()
fig.savefig('results/first_principles/fp_window_dissection.png', dpi=150)
print('saved dissection figure')
