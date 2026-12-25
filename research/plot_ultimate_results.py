# -*- coding: utf-8 -*-
"""Generate drift self-correction and ultimate architecture benchmark figures."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import os
R = Path(os.environ.get('JEPA_RESULTS_DIR', str(Path(__file__).resolve().parents[1] / 'results' / 'first_principles')))


def load(name):
    p = R / name
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else []


def mean_or_nan(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else np.nan


def plot_drift():
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2))
    ult_d = load('ultimate_drift_a.json')

    # A: U_dual 100k ARI curves (b=0.05, n=4)
    ax = axes[0, 0]
    steps = [4000, 8000, 16000, 32000, 60000, 100000]
    for nm, col, lab in [('U_dual_noanc', '#dc2626', 'U_dual WITHOUT self-correction (n=4)'),
                         ('U_dual_sc8k', '#2563eb', 'U_dual WITH internal anchor from 8k (n=4)')]:
        rs = [r for r in ult_d if r['name'] == nm and r['beta'] == 0.05 and r['T'] == 100000]
        aris = [mean_or_nan([r['trace'][str(s)]['km_ari'] for r in rs]) for s in steps]
        lms = [mean_or_nan([r['trace'][str(s)]['lin_M'] for r in rs]) for s in steps]
        ax.plot(steps, aris, 'o-', color=col, lw=2.4, markersize=6, label=lab + ' (cluster ARI)')
        ax.plot(steps, lms, ':', color=col, lw=1.6, alpha=0.7, label=lab + ' (linear linM)')
    ax.annotate('ARI melts 0.97 -> 0.21\nwhile linM still says 0.95!',
                xy=(100000, 0.206), xytext=(44000, 0.32),
                arrowprops=dict(arrowstyle='->', color='#dc2626'), color='#b91c1c', fontsize=9, fontweight='bold')
    ax.set_xlabel('Training step (decoy 100% ON the whole time)')
    ax.set_ylabel('Score (1.0 = perfect)')
    ax.set_ylim(0, 1.06)
    ax.set_title('A. Baseline drift confirmed: clusters melt silently at 10k-100k steps')
    ax.legend(fontsize=7.6, loc='lower left')
    ax.grid(alpha=0.25)

    # B: CKA and feature-scale drift on U_dual
    ax = axes[0, 1]
    ult_d_na = load('ultimate_drift_noanc_metrics.json')
    s_cka = [16000, 32000, 60000, 100000]
    for src, nm, col, lab in [(ult_d_na, 'U_dual_noanc', '#dc2626', 'No self-correction'),
                              (ult_d, 'U_dual_sc8k', '#2563eb', 'Internal anchor self-correction')]:
        rs = [r for r in src if r['name'] == nm and r['beta'] == 0.05]
        cka = [mean_or_nan([r['trace'][str(s)].get('cka_snap') for r in rs]) for s in s_cka]
        sg = [mean_or_nan([r['trace'][str(s)].get('scale_growth_vs_snap') for r in rs]) for s in s_cka]
        ax.plot(s_cka, cka, 'o-', color=col, lw=2.3, label=lab + ' (CKA vs 8k frame)')
        ax.plot(s_cka, sg, '--', color=col, lw=1.6, label=lab + ' (feature scale ratio)')
    ax.axhline(1.0, color='gray', ls=':', lw=1)
    ax.set_xlabel('Training step')
    ax.set_ylabel('Value (1.0 = unchanged from step-8000 reference)')
    ax.set_title('B. Label-free drift metrics: coordinate rotation & feature scale inflation')
    ax.legend(fontsize=8, loc='center left')
    ax.grid(alpha=0.25)

    # C: AD 60k bars on LM and ARI (b=0.05) - independent validation on single-stream PreLNResEnc
    ax = axes[1, 0]
    ad = load('ad_results.json')
    bars = [('Base (no anchor)\nsingle-stream res64', 'base'),
            ('Procrustes anchor\nlam=0.05', 'anc_procrustes[lambda_anc=0.05]'),
            ('Direct anchor\nlam=0.03', 'anc_direct[lambda_anc=0.03]')]
    x = np.arange(len(bars))
    lms, aris = [], []
    for _, key in bars:
        ms_list = [r['milestones_dict']['60000'] for r in ad if r['mech_name'] == key and r['beta'] == 0.05 and r['T'] == 60000]
        lms.append(mean_or_nan([m['lin_M'] for m in ms_list]))
        aris.append(mean_or_nan([m['km_ari'] for m in ms_list]))
    ax.bar(x - 0.18, lms, width=0.35, color='#3b82f6', label='Linear readout linM')
    ax.bar(x + 0.18, aris, width=0.35, color='#f59e0b', label='Cluster purity ARI')
    for xi, (a, b) in enumerate(zip(lms, aris)):
        ax.text(xi - 0.18, a + 0.015, f'{a:.3f}', ha='center', fontsize=8.5, fontweight='bold')
        ax.text(xi + 0.18, b + 0.015, f'{b:.3f}', ha='center', fontsize=8.5, fontweight='bold')
    ax.set_xticks(x, [b[0] for b in bars], fontsize=8.5)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Score at step 60,000 (beta=0.05, decoy ON)')
    ax.set_title('C. Independent validation on single-stream residual encoder (60k steps)')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.25)

    # D: Shock stress test (decoy gain sudden jump at step 4000)
    ax = axes[1, 1]
    sh = load('main_shock_drift.json')
    sc_steps = [4000, 4500, 6000, 12000, 20000, 30000]
    for scn, kind, col, ls, lab in [
        ('shock_g3', 'base', '#10b981', '-', 'Decoy gain 1x -> 3x at 4k (base, n=3)'),
        ('shock_g3', 'rms', '#059669', '--', 'Decoy gain 3x, + input RMSNorm (n=3)'),
        ('shock_g5_n2', 'base', '#ef4444', '-', 'Decoy 5x + noise 2x extreme shock (base, n=3)'),
        ('shock_g5_n2', 'rms', '#6366f1', '--', 'Extreme shock 5x + noise 2x, + RMSNorm (n=3)'),
    ]:
        rs = [r for r in sh if r['scenario'] == scn and r['kind'] == kind]
        if rs:
            lms = [mean_or_nan([r['trace'][str(s)]['lin_M'] for r in rs]) for s in sc_steps]
            ax.plot(sc_steps, lms, ls, color=col, lw=2.0, marker='o', label=lab)
    ax.set_xlabel('Training step (sudden environment shock at 4000 steps)')
    ax.set_ylabel('Linear readout linM under the shocked environment')
    ax.set_title('D. Sudden volume/noise shock: lattice resists (ARI 0.8+ at 3x gain)')
    ax.legend(fontsize=7.6, loc='lower right')
    ax.grid(alpha=0.25)

    fig.suptitle('Baseline Drift & Internal Self-Correction in Pure-Prediction JEPA (MSE + EMA, decoy 100% ON)',
                 fontsize=14, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(R / 'fp_drift_self_correction.png', dpi=150)
    plt.close(fig)
    print('saved fp_drift_self_correction.png')


def plot_benchmark():
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    ult = load('ultimate_grid.json')
    ws4 = load('ws_part_final4_0.json')

    betas = [0.1, 0.05, 0.03, 0.02]
    T_map = {0.1: 4000, 0.05: 4000, 0.03: 8000, 0.02: 16000}

    def collect_u(name, b):
        T = T_map[b]
        return [(r['final']['lin_M'], r['final']['km_ari']) for r in ult if r['name'] == name and r['beta'] == b and r['T'] == T]

    def collect_ws(name, b):
        T = T_map[b]
        return [(r['lin_M'], r['km_ari']) for r in ws4 if r['config_name'] == name and r['beta'] == b and r['T'] == T]

    hist_single = {0.1: [(0.993, 0.987)], 0.05: [(0.953, 0.899)], 0.03: [(0.851, 0.606)], 0.02: [(0.569, 0.0)]}
    series = [
        ('Old plain MLP (EMA=0.99, decoy ON)', 'dead', '#9ca3af', 's'),
        ('Single-frame PreLNResEnc (no context)', 'single', '#60a5fa', '^'),
        ('Ultimate U_dual (raw + 8 past frames, single-hor pure MSE)', 'udual', '#2563eb', 'o'),
        ('WS c4l8 multi-horizon (auxiliary comparison)', 'wsc4', '#10b981', 'D'),
    ]
    xpos_all = np.arange(len(betas))
    for col, idx, title, ylabel in [
        (axes[0], 0, 'A. Linear readout (linM) across signal strengths', 'linM (chance = 0.125)'),
        (axes[1], 1, 'B. Cluster purity (KMeans ARI) across signal strengths', 'Cluster ARI (1.0 = perfect 8 clusters)'),
    ]:
        for label, code, color, mk in series:
            xs, ys, ymins, ymaxs = [], [], [], []
            for b in betas:
                if code == 'dead':
                    vals = [(0.12, 0.0)]
                elif code == 'single':
                    vals = hist_single[b]
                elif code == 'udual':
                    vals = collect_u('U_dual', b)
                else:
                    vals = collect_ws('c4l8_mh_lr25_wd0', b)
                if not vals:
                    continue
                arr = [v[idx] for v in vals]
                xs.append(b)
                ys.append(np.mean(arr))
                ymins.append(np.min(arr))
                ymaxs.append(np.max(arr))
            xp = [betas.index(x) for x in xs]
            col.plot(xp, ys, marker=mk, color=color, lw=2.3, markersize=7, label=label)
            if code != 'dead':
                col.fill_between(xp, ymins, ymaxs, color=color, alpha=0.10)
        col.axhline(0.125, color='gray', ls=':', lw=1)
        col.set_xticks(xpos_all, [f'beta={b}\n(T={T_map[b]//1000}k steps)' for b in betas])
        col.set_ylim(-0.04, 1.06)
        col.set_title(title, fontweight='bold')
        col.set_ylabel(ylabel)
        col.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=9.5, frameon=True)

    fig.suptitle('U_dual Architecture Benchmark: Pure MSE + Single Standard EMA=0.99, Decoy 100% ON\n'
                 'U_dual uses one fixed hyperparameter recipe across all betas and worlds (shaded band = min-max over seeds & worlds)',
                 fontsize=11.8, fontweight='bold')
    fig.tight_layout(rect=[0, 0.15, 1, 0.91])
    fig.savefig(R / 'fp_ultimate_arch_benchmark.png', dpi=150)
    plt.close(fig)
    print('saved fp_ultimate_arch_benchmark.png')


if __name__ == '__main__':
    plot_drift()
    plot_benchmark()
