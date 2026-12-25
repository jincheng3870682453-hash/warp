# -*- coding: utf-8 -*-
"""
Analyze birth-window scan (model-free interpolation + exponential time constant).
Validates W*(beta) formula on held-out betas 0.025 and 0.07, tests absolute steps vs ratio W/T.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import os
ROOT = Path(os.environ.get('JEPA_RESULTS_DIR', str(Path(__file__).resolve().parents[1] / 'results' / 'first_principles')))
rows = json.loads((ROOT / 'fp_window_law_scan.json').read_text(encoding='utf-8'))


def interp_cross(ws, vals, target):
    for i in range(1, len(ws)):
        if vals[i] >= target and vals[i - 1] < target:
            t = (target - vals[i - 1]) / (vals[i] - vals[i - 1] + 1e-12)
            return float(ws[i - 1] + t * (ws[i] - ws[i - 1]))
    return None


groups = {}
keys = sorted({(r['beta'], r['T']) for r in rows})
for beta, T in keys:
    ws = sorted({r['win'] for r in rows if r['beta'] == beta and r['T'] == T})
    sub_by_w = {w: [r for r in rows if r['beta'] == beta and r['T'] == T and r['win'] == w] for w in ws}
    lm = np.array([np.mean([r['lin_M'] for r in sub_by_w[w]]) for w in ws])
    ari = np.array([np.mean([r['km_ari'] for r in sub_by_w[w]]) for w in ws])
    p85 = np.array([np.mean([r['lin_M'] > 0.85 for r in sub_by_w[w]]) for w in ws])
    # plateau ceiling: mean of top-3 settings to be robust to plateau noise
    L0 = float(np.mean(lm[:3]))  # W=0,10,20 for T=4000; W=50,100 for coarse grids
    L0 = float(lm[0])
    Lc = float(np.sort(lm)[-3:].mean())
    w_half = interp_cross(ws, lm, L0 + 0.5 * (Lc - L0))
    w_80 = interp_cross(ws, lm, L0 + 0.8 * (Lc - L0))
    w85 = interp_cross(ws, lm, 0.85)
    wmin_p85 = next((int(w) for w, p in zip(ws, p85) if p >= 1.0), None)
    w95_ceil = next((int(w) for w, v in zip(ws, lm) if v >= 0.95 * Lc), None)
    # exponential saturation fit L(W) = Linf - (Linf - L0)*exp(-W/tau) on rising region W <= 3*w_80 (or all if None)
    w_max_fit = (3 * w_80) if w_80 is not None else ws[-1]
    mask = np.array(ws) <= max(w_max_fit, 100.0)
    wfit = np.array(ws, dtype=float)[mask]
    yfit = lm[mask]

    def exp_sat(W, L0p, Linf, tau):
        return Linf - (Linf - L0p) * np.exp(-W / tau)
    try:
        popt, _ = curve_fit(exp_sat, wfit, yfit, p0=[L0, Lc, max(w_half or 50.0, 5.0)],
                            bounds=([0.05, 0.1, 1.0], [0.3, 1.0, 3000.0]), maxfev=20000)
        L0e, Linfe, tau = [float(x) for x in popt]
        r2 = 1.0 - float(np.sum((yfit - exp_sat(wfit, *popt)) ** 2) / np.sum((yfit - yfit.mean()) ** 2))
    except Exception:
        L0e, Linfe, tau, r2 = L0, Lc, float(w_half or 0.0), 0.0

    groups[(beta, T)] = dict(
        beta=beta, T=T, L_max=Lc, L0=L0,
        W_peak=float(ws[int(np.argmax(lm))]),
        W_best_ari=float(ws[int(np.argmax(ari))]),
        ARI_best=float(np.max(ari)),
        ARI_at_W1000=float(ari[-1]),
        W_gain_half=w_half, W_gain_80=w_80, W85=w85,
        W_min_all4_above085=wmin_p85, W95_ceiling=w95_ceil,
        tau_exp=tau, exp_fit_R2=r2,
        rows=[dict(W=float(w), ratio=float(w / T), lin_M=float(v), km_ari=float(a), P85=float(p))
              for w, v, a, p in zip(ws, lm, ari, p85)])

# 1) Absolute steps vs fraction of T
scale_test = []
for beta in [0.02, 0.05, 0.1]:
    f = [groups[(beta, T)] for T in [2000, 4000, 8000]]
    wp = [x['W_peak'] for x in f]
    wb = [x['W_best_ari'] for x in f]
    # smallest W with mean linM >= 0.90 for strong betas (0.05, 0.1)
    w90 = []
    for x in f:
        cross = interp_cross([r['W'] for r in x['rows']], [r['lin_M'] for r in x['rows']], 0.90)
        w90.append(cross)
    w90_valid = [v for v in w90 if v is not None]
    scale_test.append(dict(
        beta=beta,
        W_peak=[float(v) for v in wp], W_peak_cv=float(np.std(wp) / np.mean(wp)),
        ratio_at_W_peak_cv=float(np.std([w / T for w, T in zip(wp, [2000, 4000, 8000])]) /
                               np.mean([w / T for w, T in zip(wp, [2000, 4000, 8000])])),
        W90_cross=[float(v) if v is not None else None for v in w90],
        W90_cv_abs=float(np.std(w90_valid) / np.mean(w90_valid)) if len(w90_valid) == 3 else None,
        W90_cv_ratio=float(np.std([v / T for v, T in zip(w90, [2000, 4000, 8000]) if v is not None]) /
                           np.mean([v / T for v, T in zip(w90, [2000, 4000, 8000]) if v is not None]))
        if len(w90_valid) == 3 else None,
        ARI_best_per_T=wb,
    ))

# 2) Fit power law W = a * beta^(-p) on training betas at T=4000, validate on held-out 0.025, 0.07
train_betas = [0.015, 0.02, 0.03, 0.05, 0.1]
test_betas = [0.025, 0.07]
laws = {}
for key in ['W_gain_half', 'W_gain_80', 'W_min_all4_above085', 'tau_exp']:
    pairs = [(b, groups[(b, 4000)][key]) for b in train_betas if groups[(b, 4000)][key] is not None]
    xs = np.array([p[0] for p in pairs])
    ys = np.array([p[1] for p in pairs])
    slope, intercept = np.polyfit(np.log(xs), np.log(ys), 1)
    p = -float(slope)
    a = float(np.exp(intercept))
    # also fixed exponent p=2 (SNR ~ beta^2) scaled by geometric mean
    c2 = float(np.exp(np.mean(np.log(ys) + 2.0 * np.log(xs))))
    preds_test = {}
    for b in test_betas:
        act = groups[(b, 4000)][key]
        preds_test[b] = dict(pred_power=float(a * b ** (-p)),
                             pred_p2=float(c2 * b ** (-2.0)),
                             actual=float(act) if act is not None else None)
    train_fit_rel_err = [abs(a * b ** (-p) - y) / y for b, y in zip(xs, ys)]
    laws[key] = dict(model=f'W = a * beta^(-p)', a=a, p=p, c_for_p2=c2,
                     train_rel_err_mean=float(np.mean(train_fit_rel_err)),
                     train_preds={str(b): float(a * b ** (-p)) for b in xs},
                     train_actual={str(b): float(y) for b, y in zip(xs, ys)},
                     held_out=preds_test)

summary = dict(
    scale_test=scale_test,
    table_T4000=[{k: v for k, v in groups[(b, 4000)].items() if k != 'rows'}
                 for b in [0.015, 0.02, 0.025, 0.03, 0.05, 0.07, 0.1]],
    laws=laws,
)
(ROOT / 'fp_window_law_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

print('=== Absolute vs Ratio ===')
for s in scale_test:
    print(f"beta={s['beta']}: W_peak T=2k/4k/8k = {s['W_peak']} (CV={s['W_peak_cv']:.2f}, ratio CV={s['ratio_at_W_peak_cv']:.2f}); "
          f"W reaching 0.90 = {s['W90_cross']} (CV_abs={s['W90_cv_abs']}, CV_ratio={s['W90_cv_ratio']})")

print('\n=== T=4000 Model-free Summary ===')
for t in summary['table_T4000']:
    print(f"beta={t['beta']:<5} ceiling={t['L_max']:.3f} W_half={t['W_gain_half'] and round(t['W_gain_half'],1)} "
          f"W_80={t['W_gain_80'] and round(t['W_gain_80'],1)} W_min4/4(>0.85)={t['W_min_all4_above085']} "
          f"W_bestARI={t['W_best_ari']:.0f}(ARI={t['ARI_best']:.2f}) ARI_last={t['ARI_at_W1000']:.2f} tau={t['tau_exp']:.1f}(R2={t['exp_fit_R2']:.3f})")

print('\n=== Laws ===')
for key, L in laws.items():
    print(f"{key}: a={L['a']:.4f}, p={L['p']:.2f}, mean train rel err={L['train_rel_err_mean']:.1%}")
    for b, d in L['held_out'].items():
        print(f"  held-out beta={b}: pred(pow)={d['pred_power']:.1f}, pred(beta^-2)={d['pred_p2']:.1f}, actual={d['actual'] and round(d['actual'],1)}")

# Markdown table
md = ['| beta（模态信号强度） | 极限读出率天花板 | 半饱和窗口 W_half | 80% 饱和窗口 W_80 | 4/4 全成核最小窗口 | 最干净晶格窗口 W_bestARI（对应 ARI） | 窗口过长代价（末端 ARI） |',
      '|---|---|---|---|---|---|---|']
for t in summary['table_T4000']:
    wh = f"{t['W_gain_half']:.0f}" if t['W_gain_half'] is not None else '—'
    w8 = f"{t['W_gain_80']:.0f}" if t['W_gain_80'] is not None else '—'
    wm = f"{t['W_min_all4_above085']}" if t['W_min_all4_above085'] is not None else '达不到 0.85'
    md.append(f"| {t['beta']} | {t['L_max']:.3f} | {wh} | {w8} | {wm} | {t['W_best_ari']:.0f}（{t['ARI_best']:.2f}） | {t['ARI_at_W1000']:.2f} |")
(ROOT / 'window_law_table.md').write_text('\n'.join(md), encoding='utf-8')

# Plot 2x2
plt.rcParams['font.family'] = 'DejaVu Sans'
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
colors = {0.015: '#8c564b', 0.02: '#d62728', 0.025: '#ff9896', 0.03: '#ff7f0e', 0.05: '#1f77b4', 0.07: '#2ca02c', 0.1: '#9467bd'}

ax = axes[0, 0]
for b in [0.015, 0.02, 0.03, 0.05, 0.07, 0.1]:
    g = groups[(b, 4000)]
    ax.plot([r['W'] for r in g['rows']], [r['lin_M'] for r in g['rows']], 'o-', ms=4, color=colors[b], label=f'beta={b}')
ax.axhline(0.125, color='gray', ls=':', lw=1, label='chance = 0.125')
ax.set_xscale('log')
ax.set_xlabel('Clean birth window W (steps, log scale)')
ax.set_ylabel('Mode linear readout accuracy (linM)')
ax.set_title('A. Birth window threshold vs signal strength (T=4000)')
ax.legend(fontsize=8, loc='lower right')
ax.grid(alpha=0.25)

ax = axes[0, 1]
for b in [0.03, 0.05, 0.07, 0.1]:
    g = groups[(b, 4000)]
    ax.plot([r['W'] for r in g['rows']], [r['km_ari'] for r in g['rows']], 's-', ms=4, color=colors[b], label=f'beta={b}')
ax.set_xscale('log')
ax.set_xlabel('Clean birth window W (steps, log scale)')
ax.set_ylabel('KMeans ARI (geometry purity)')
ax.set_title('B. Longer window != cleaner lattice (ARI peaks early)')
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1, 0]
L80 = laws['W_gain_80']
Lh = laws['W_gain_half']
bg = np.linspace(0.014, 0.11, 100)
ax.plot(bg, L80['a'] * bg ** (-L80['p']), '-', color='#1f77b4', lw=2, label=f"W80 fit = {L80['a']:.4f}*beta^(-{L80['p']:.2f})")
ax.plot(bg, Lh['a'] * bg ** (-Lh['p']), '--', color='#ff7f0e', lw=2, label=f"Whalf fit = {Lh['a']:.4f}*beta^(-{Lh['p']:.2f})")
ax.plot(train_betas, [groups[(b, 4000)]['W_gain_80'] for b in train_betas], 'o', color='#1f77b4', ms=8, label='train W80')
ax.plot(train_betas, [groups[(b, 4000)]['W_gain_half'] for b in train_betas], 'o', color='#ff7f0e', ms=8, label='train Whalf')
ax.plot(test_betas, [groups[(b, 4000)]['W_gain_80'] for b in test_betas], '*', color='red', ms=16, label='HELD-OUT W80')
ax.plot(test_betas, [groups[(b, 4000)]['W_gain_half'] for b in test_betas], '*', color='black', ms=16, label='HELD-OUT Whalf')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Mode signal strength beta (log scale)')
ax.set_ylabel('Window steps (log scale)')
ax.set_title('C. Empirical formula vs held-out betas (stars)')
ax.legend(fontsize=7.5, loc='upper right')
ax.grid(alpha=0.25, which='both')

ax = axes[1, 1]
for T, ls in [(2000, '--'), (4000, '-'), (8000, ':')]:
    g5 = groups[(0.05, T)]
    g2 = groups[(0.02, T)]
    ax.plot([r['W'] for r in g5['rows']], [r['lin_M'] for r in g5['rows']], ls, marker='o', ms=3, color='tab:blue', label=f'beta=0.05, T={T}')
    ax.plot([r['W'] for r in g2['rows']], [r['lin_M'] for r in g2['rows']], ls, marker='s', ms=3, color='tab:red', label=f'beta=0.02, T={T}')
ax.set_xscale('log')
ax.set_xlabel('Window W in ABSOLUTE steps (log scale)')
ax.set_ylabel('Mode linear readout (linM)')
ax.set_title('D. Curves for T=2k/4k/8k align on absolute W axis')
ax.legend(fontsize=7.5)
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(ROOT / 'fp_window_law_fit.png', dpi=140)
print('\nSaved.')
