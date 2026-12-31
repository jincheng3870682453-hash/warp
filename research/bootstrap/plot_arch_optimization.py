# -*- coding: utf-8 -*-
"""Plot the final minimal Residual-JEPA architecture and its measured ablation / benchmark evidence."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2] / 'results/first_principles'
plt.rcParams['font.family'] = 'DejaVu Sans'

C_STU = '#dbeafe'
C_STU_E = '#2563eb'
C_TEA = '#ccfbf1'
C_TEA_E = '#0d9488'
C_LOSS = '#fef3c7'
C_LOSS_E = '#d97706'
C_RES = '#ea580c'


def draw_box(ax, x, y, w, h, title, sub='', fc='white', ec='#333333', lw=1.4):
    box = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.018',
                         linewidth=lw, edgecolor=ec, facecolor=fc)
    ax.add_patch(box)
    cy = y + h * (0.65 if sub else 0.5)
    ax.text(x + w / 2, cy, title, ha='center', va='center', fontsize=10.5, fontweight='bold', color='#111827')
    if sub:
        ax.text(x + w / 2, y + h * 0.27, sub, ha='center', va='center', fontsize=8.5, color='#374151')


def arrow(ax, x1, y1, x2, y2, color='#4b5563', rad=0.0, style='-', lw=1.5):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=13,
                        linewidth=lw, color=color, linestyle=style,
                        connectionstyle=f'arc3,rad={rad}')
    ax.add_patch(a)


def plot_structure():
    fig, ax = plt.subplots(figsize=(12, 7.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.text(0.5, 0.965, 'Minimal Endogenous JEPA: Residual-Highway Encoder + Standard EMA=0.99',
            ha='center', va='center', fontsize=14.5, fontweight='bold', color='#111827')
    ax.text(0.5, 0.927, 'Decoy 100% ON from step 0 | Pure MSE only | One student, one standard EMA teacher | No anchors, no banks, no extra loss terms',
            ha='center', va='center', fontsize=9.5, color='#4b5563')

    draw_box(ax, 0.22, 0.80, 0.56, 0.09, 'Raw Noisy Observation x_t  (128-D)',
             'weak mode signature + 36x-energy decoy + spikes + noise', '#f3f4f6', '#6b7280')

    # Student container
    stu_box = FancyBboxPatch((0.04, 0.39), 0.44, 0.34, boxstyle='round,pad=0.012,rounding_size=0.02',
                            linewidth=1.4, edgecolor=C_STU_E, facecolor='#f8fbff')
    ax.add_patch(stu_box)
    ax.text(0.26, 0.70, 'Student Encoder: PreLN Residual MLP (dz=64)', ha='center', fontsize=11, fontweight='bold', color=C_STU_E)
    draw_box(ax, 0.10, 0.60, 0.32, 0.065, 'Input Stem: Linear(128->256) + SiLU', '', C_STU, C_STU_E)
    draw_box(ax, 0.12, 0.49, 0.28, 0.075, '2x Residual Block (Pre-LN)', 'h <- h + SiLU(W * LayerNorm(h))', C_STU, C_STU_E)
    draw_box(ax, 0.14, 0.405, 0.24, 0.06, 'Linear(256 -> 64)', '', C_STU, C_STU_E)

    # Residual highway arrow (bypass!)
    ax.plot([0.075, 0.075, 0.26], [0.632, 0.575, 0.575], color=C_RES, lw=2.2)
    ax.text(0.058, 0.575, 'Residual\nhighway', fontsize=8, color=C_RES, ha='right', va='center', fontweight='bold')

    # Predictor
    draw_box(ax, 0.09, 0.23, 0.34, 0.10, 'Predictor MLP', 'Linear(64->256)->SiLU->Linear(256->64)', C_STU, C_STU_E)

    # Teacher
    draw_box(ax, 0.59, 0.55, 0.36, 0.14, 'ONE Standard EMA Teacher',
             'Same PreLN Residual architecture\nEMA = 0.99 (or 0.95~0.997), no anchor needed', C_TEA, C_TEA_E)
    draw_box(ax, 0.61, 0.23, 0.32, 0.10, 'Target Feature (stop-grad)',
             't_target = TEnc(x_{t+4})', C_TEA, C_TEA_E)
    draw_box(ax, 0.33, 0.105, 0.34, 0.085, 'Pure MSE Loss', 'MSE( Pred(z_t) ,  t_target )', C_LOSS, C_LOSS_E)

    arrow(ax, 0.30, 0.80, 0.26, 0.667, C_STU_E)
    arrow(ax, 0.72, 0.80, 0.77, 0.69, C_TEA_E)
    arrow(ax, 0.26, 0.39, 0.26, 0.33, C_STU_E)
    arrow(ax, 0.26, 0.23, 0.45, 0.19, C_STU_E)
    arrow(ax, 0.77, 0.55, 0.77, 0.33, C_TEA_E)
    arrow(ax, 0.61, 0.28, 0.64, 0.19, C_TEA_E)

    # SGD gradient dashed arrow back to student
    ax.plot([0.33, 0.02, 0.02, 0.04], [0.145, 0.145, 0.50, 0.50], color=C_STU_E, lw=1.4, ls='--')
    arrow(ax, 0.01, 0.50, 0.04, 0.50, C_STU_E, style='--')
    ax.text(0.016, 0.32, 'SGD grad', rotation=90, fontsize=8.5, color=C_STU_E, va='center')

    # EMA param copy arrow
    arrow(ax, 0.48, 0.66, 0.59, 0.63, C_TEA_E, lw=2.0)
    ax.text(0.535, 0.685, 'EMA=0.99\ncopy', ha='center', fontsize=8.5, color=C_TEA_E, fontweight='bold')

    ax.text(0.5, 0.018, 'Ablation truth: LayerNorm WITHOUT residual skip still dies at linM=0.12; residual skip WITHOUT LayerNorm already ignites (ARI~0.78-0.95).\n'
                        'The residual highway lets initial mode-seed features bypass decoy-dominated gradient rewriting of hidden layers.',
            ha='center', va='bottom', fontsize=9, color='#1f2937')
    fig.subplots_adjust(top=0.89, bottom=0.11, left=0.02, right=0.98)
    fig.savefig(ROOT / 'fp_arch_v2_structure.png', dpi=150)
    plt.close(fig)


def plot_results():
    follow = json.loads((ROOT / 'fp_slow_teacher_followup.json').read_text(encoding='utf-8'))
    skel = json.loads((ROOT / 'fp_arch_skel_truth.json').read_text(encoding='utf-8'))
    rln = json.loads((ROOT / 'fp_arch_res_vs_ln.json').read_text(encoding='utf-8'))
    fin = json.loads((ROOT / 'fp_final_res_jepa_verify.json').read_text(encoding='utf-8'))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8))

    # Panel A: beta=0.05 learning curves (matched n=1024 probe at milestones)
    ax = axes[0, 0]
    old_tr = [r for r in follow if r['beta'] == 0.05 and r['ema'] == 0.9995 and r['T'] == 16000]
    common_s = [500, 1000, 2000, 3000, 4000, 6000, 8000]
    old_lm = [np.mean([r['trace'][str(s)][0] for r in old_tr]) for s in common_s]
    old_ari = [np.mean([max(0.0, r['trace'][str(s)][1]) for r in old_tr]) for s in common_s]

    new_tr = [r for r in fin if r['world_seed'] == 4242 and r['beta'] == 0.05 and r['T'] == 8000 and r['ema'] == 0.99]
    new_lm = [np.mean([r['trace'][str(s)][0] for r in new_tr]) for s in common_s]
    new_ari = [np.mean([max(0.0, r['trace'][str(s)][1]) for r in new_tr]) for s in common_s]
    ax.plot(common_s, old_lm, color='#6b7280', linestyle='--', marker='o', ms=4, label='Old MLP + slow EMA=0.9995: linM')
    ax.plot(common_s, old_ari, color='#9ca3af', linestyle=':', marker='x', ms=5, label='Old MLP + slow EMA=0.9995: ARI')
    ax.plot(common_s, new_lm, color='#2563eb', linewidth=2.2, marker='o', ms=4, label='New Residual JEPA + EMA=0.99: linM')
    ax.plot(common_s, new_ari, color='#0d9488', linewidth=2.2, marker='s', ms=4, label='New Residual JEPA + EMA=0.99: ARI')
    f4 = [r for r in fin if r['world_seed'] == 4242 and r['beta'] == 0.05 and r['T'] == 4000 and r['ema'] == 0.99]
    lm4, ari4 = np.mean([r['lin_M'] for r in f4]), np.mean([r['km_ari'] for r in f4])
    ax.scatter([4000], [lm4], color='#2563eb', s=110, marker='*', zorder=5)
    ax.scatter([4000], [ari4], color='#0d9488', s=110, marker='*', zorder=5)
    ax.annotate(f'T=4000 full probe:\nlinM={lm4:.3f}, ARI={ari4:.3f}', xy=(4000, lm4), xytext=(4200, 0.62),
                arrowprops=dict(arrowstyle='->', color='#374151'), fontsize=8.5)
    ax.axhline(0.125, color='#ef4444', lw=0.8, ls='-.', alpha=0.6)
    ax.set_xlabel('Training steps (decoy 100% ON, pure MSE)')
    ax.set_ylabel('Score')
    ax.set_ylim(-0.05, 1.05)
    ax.set_title('A. beta=0.05: standard EMA=0.99 ignites 4x faster & harder')
    ax.legend(fontsize=7.8, loc='lower right')
    ax.grid(alpha=0.2)

    # Panel B: component ablation at T=4000, dz=64 (where applicable)
    ax = axes[0, 1]
    def mean_ari_rln(vname, b):
        sub = [r for r in rln if r['var'] == vname and r['dz'] == 64 and r['beta'] == b]
        return np.mean([max(0.0, r['km_ari']) for r in sub])
    abl_labels = ['Plain MLP\n(no skip, no LN)', 'LN only\n(pre-LN, no skip)', 'Out-LN only\n(no skip)',
                  'Residual only\n(no LayerNorm)', 'Residual\n+ pre-LN']
    a5 = [0.0, mean_ari_rln('LN_only_noRes_pre', 0.05), mean_ari_rln('plainMLP_outLN', 0.05),
          mean_ari_rln('res_only_noLN', 0.05), mean_ari_rln('res_LN_pre', 0.05)]
    a10 = [0.0, mean_ari_rln('LN_only_noRes_pre', 0.1), mean_ari_rln('plainMLP_outLN', 0.1),
           mean_ari_rln('res_only_noLN', 0.1), mean_ari_rln('res_LN_pre', 0.1)]
    x = np.arange(len(abl_labels)); w = 0.36
    ax.bar(x - w / 2, a5, w, color='#60a5fa', label='beta=0.05 ARI')
    ax.bar(x + w / 2, a10, w, color='#14b8a6', label='beta=0.1 ARI')
    for i, (v5, v10) in enumerate(zip(a5, a10)):
        ax.text(i - w / 2, v5 + 0.02, f'{v5:.2f}', ha='center', fontsize=8)
        ax.text(i + w / 2, v10 + 0.02, f'{v10:.2f}', ha='center', fontsize=8)
    ax.set_xticks(x, abl_labels, fontsize=8)
    ax.set_ylabel('Cluster purity (KMeans ARI)')
    ax.set_ylim(0, 1.08)
    ax.set_title('B. Causal ablation (all single EMA=0.99, T=4000): residual skip is the key')
    ax.legend(fontsize=8.5, loc='upper left')
    ax.grid(alpha=0.2, axis='y')

    # Panel C: single-EMA plateau on Residual-LN encoder dz=64
    ax = axes[1, 0]
    emas_sorted = sorted({r['ema'] for r in skel['single_ema_sweep_res64']} | {0.99, 0.995})
    def sweep_val(ema, b, key):
        pool = [r for r in skel['single_ema_sweep_res64'] if r['ema'] == ema and r['beta'] == b]
        if ema in (0.99, 0.995):
            pool = [r for r in skel['skel_ema_ablation'] if r['enc_type'] == 'res' and r['dz'] == 64 and r['ema'] == ema and r['beta'] == b]
        return np.mean([r[key] for r in pool])
    lm_b5 = [sweep_val(e, 0.05, 'lin_M') for e in emas_sorted]
    ar_b5 = [sweep_val(e, 0.05, 'km_ari') for e in emas_sorted]
    ar_b10 = [sweep_val(e, 0.1, 'km_ari') for e in emas_sorted]
    xs = [1.0 - e for e in emas_sorted]
    ax.plot(xs, lm_b5, 'o-', color='#2563eb', label='linM (beta=0.05)')
    ax.plot(xs, ar_b5, 's-', color='#0d9488', label='ARI (beta=0.05)')
    ax.plot(xs, ar_b10, '^-', color='#f59e0b', label='ARI (beta=0.1)')
    ax.axhline(0.125, color='#ef4444', ls='--', lw=1.2, label='Old plain MLP linM (dead for EMA<=0.995)')
    ax.axvspan(0.0025, 0.06, color='#10b981', alpha=0.07)
    ax.text(0.013, 0.42, 'Wide working plateau\nm = 0.95 ~ 0.997 all ignite', ha='center', fontsize=8.5, color='#047857')
    ax.set_xscale('log')
    ax.set_xlim(0.0008, 0.07)
    ax.set_xlabel('Teacher step rate (1 - EMA), log scale (left = fast 0.95, right = slow 0.999)')
    ax.set_ylabel('Score at T=4000')
    ax.set_ylim(-0.03, 1.05)
    ax.set_title('C. Standard EMA=0.99 works across a wide inertia range')
    ax.legend(fontsize=8, loc='lower left')
    ax.grid(alpha=0.2)

    # Panel D: final signal frontier on original world ws=4242 vs old best single EMA
    ax = axes[1, 1]
    betas = [0.1, 0.05, 0.03, 0.02]
    xlabels = ['beta=0.1\n(T=4000)', 'beta=0.05\n(T=8000)', 'beta=0.03\n(T=8000, unseen)', 'beta=0.02\n(T=16000)']
    new_lm, new_ar, old_lm, old_ar = [], [], [], []
    for b in betas:
        Ts = {0.1: 4000, 0.05: 8000, 0.03: 8000, 0.02: 16000}[b]
        sub_n = [r for r in fin if r['world_seed'] == 4242 and r['beta'] == b and r['T'] == Ts and r['ema'] == 0.99]
        best_e = max([0.999, 0.9995], key=lambda e: np.mean([r['km_ari'] for r in follow if r['beta'] == b and r['ema'] == e and r['T'] == 16000]))
        sub_o = [r for r in follow if r['beta'] == b and r['ema'] == best_e and r['T'] == 16000]
        new_lm.append(np.mean([r['lin_M'] for r in sub_n]))
        new_ar.append(max(0.0, np.mean([r['km_ari'] for r in sub_n])))
        old_lm.append(np.mean([r['lin_M'] for r in sub_o]))
        old_ar.append(max(0.0, np.mean([r['km_ari'] for r in sub_o])))
    x = np.arange(len(betas)); bw = 0.2
    ax.bar(x - 1.5 * bw, old_lm, bw, color='#9ca3af', label='Old best single-EMA linM (all T=16k)')
    ax.bar(x - 0.5 * bw, new_lm, bw, color='#2563eb', label='New Residual JEPA linM')
    ax.bar(x + 0.5 * bw, old_ar, bw, color='#d1d5db', hatch='//', label='Old best ARI')
    ax.bar(x + 1.5 * bw, new_ar, bw, color='#0d9488', label='New Residual JEPA ARI')
    ax.set_xticks(x, xlabels, fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_title('D. New architecture pushes both speed and weak-signal frontier')
    ax.legend(fontsize=7.5, ncol=2, loc='upper right')
    ax.grid(alpha=0.2, axis='y')

    fig.tight_layout()
    fig.savefig(ROOT / 'fp_arch_optimization.png', dpi=150)
    plt.close(fig)
    print('saved fp_arch_v2_structure.png and fp_arch_optimization.png')


if __name__ == '__main__':
    plot_structure()
    plot_results()
