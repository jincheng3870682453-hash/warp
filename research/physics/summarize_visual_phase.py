"""Summarize visual JEPA crystallization / nucleation grid and plot figures.

Usage:
  python -m research.physics.summarize_visual_phase \
      --json results/visual_phase/visual_phase_expanded_cuda.json
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
plt.rcParams['font.family'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 9.5
plt.rcParams['axes.titlesize'] = 10.5
plt.rcParams['figure.dpi'] = 150

C_REG = {
    'bare': '#555555',
    'sigreg': '#d62728',
    'mom2': '#ff7f0e',
    'vic': '#2ca02c',
    'hard_nce': '#1f77b4',
    'soft_nce': '#9467bd',
}

METRICS = [
    'z_readout', 'factor_acc', 'plan_succ', 'plan_ham', 'same_state_cos',
    'erank', 'erank_centroid', 'k_topo', 'topo_width', 'l_topo', 'km_ari',
    'g_add_r2', 'g_overlap', 'angle_mean_deg', 'angle_dev_deg', 'norm_cv',
]


def classify_phase(r):
    """Heuristic visual-phase label aligned with v0.7 P0/P1/P2/P3 intuition."""
    cos = r['same_state_cos']
    kt = r['k_topo']
    tw = r['topo_width']
    read = r['z_readout']
    if cos >= 0.95 and kt in (27, 81) and tw >= 0.35 and r['km_ari'] >= 0.7:
        return 'P2_crystal'
    if cos >= 0.90 and kt in (3, 9, 27) and tw >= 0.25:
        return 'P0_aliased'
    if read >= 0.40 and cos < 0.95:
        return 'P3_suspension'
    return 'P1_fluid_or_partial'


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['reg'], r['w'], r['proto'])].append(r)
    summary = []
    for (reg, w, proto), rs in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        item = {'reg': reg, 'w': w, 'proto': proto, 'n': len(rs), 'phases': [classify_phase(r) for r in rs]}
        for m in METRICS:
            vals = [float(r[m]) for r in rs]
            item[m + '_mean'] = round(float(np.mean(vals)), 4)
            item[m + '_std'] = round(float(np.std(vals)), 4)
        summary.append(item)

    # Paired nucleation comparison (seeded vs scratch for identical reg,w,seed)
    lookup = {(r['reg'], r['w'], r['proto'], r['seed']): r for r in rows}
    pairs = []
    targets = sorted(set((r['reg'], r['w']) for r in rows))
    from scipy.stats import wilcoxon, ttest_rel
    for reg, w in targets:
        seeds = sorted(set(r['seed'] for r in rows if r['reg'] == reg and r['w'] == w and r['proto'] == 'scratch'))
        common = [s for s in seeds if (reg, w, 'seeded', s) in lookup]
        if not common:
            continue
        entry = {'reg': reg, 'w': w, 'seeds': common}
        for m in ['z_readout', 'plan_succ', 'same_state_cos', 'erank', 'km_ari']:
            a = np.array([lookup[(reg, w, 'scratch', s)][m] for s in common], dtype=float)
            b = np.array([lookup[(reg, w, 'seeded', s)][m] for s in common], dtype=float)
            d = b - a
            entry[m + '_scratch'] = round(float(a.mean()), 4)
            entry[m + '_seeded'] = round(float(b.mean()), 4)
            entry[m + '_delta'] = round(float(d.mean()), 4)
            entry[m + '_wins'] = int((d > 0).sum())
            if len(common) >= 3 and np.any(np.abs(d) > 1e-9):
                try:
                    entry[m + '_wilcoxon_p'] = float(wilcoxon(d).pvalue)
                except Exception:
                    entry[m + '_wilcoxon_p'] = None
            if len(common) >= 2:
                try:
                    entry[m + '_t_p'] = float(ttest_rel(b, a).pvalue)
                except Exception:
                    entry[m + '_t_p'] = None
        pairs.append(entry)

    # Self-unlearning indicator from track curves (max readout minus final readout)
    unlearning = []
    for r in rows:
        tr = r.get('track') or []
        if len(tr) >= 2:
            peak = max(t['z_readout'] for t in tr)
            fin = tr[-1]['z_readout']
            unlearning.append({'tag': r['tag'], 'peak_readout': peak, 'final_readout': fin,
                               'drop': round(peak - fin, 4)})
    unlearning.sort(key=lambda x: -x['drop'])
    return {'n_rows': len(rows), 'summary': summary, 'paired_seeded_vs_scratch': pairs,
            'top_unlearning': unlearning[:12]}


def make_figures(rows, summ, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    # ---- Figure V1: phase map, readout-plan relation, k_topo quantization, track curves ----
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10))

    ax = axes[0, 0]
    for reg in sorted(set(r['reg'] for r in rows)):
        rs_s = [r for r in rows if r['reg'] == reg and r['proto'] == 'scratch']
        rs_d = [r for r in rows if r['reg'] == reg and r['proto'] == 'seeded']
        ax.scatter([r['same_state_cos'] for r in rs_s], [r['erank'] for r in rs_s],
                   s=45, color=C_REG.get(reg, '#333'), alpha=0.85, edgecolors='k', linewidths=0.4)
        ax.scatter([r['same_state_cos'] for r in rs_d], [r['erank'] for r in rs_d],
                   s=60, marker='^', facecolors='none', edgecolors=C_REG.get(reg, '#333'), linewidths=1.3)
    ax.axhline(8.0, color='gray', ls='--', lw=1, label='内禀维度 8 (4×2)')
    ax.set_xlabel('抗噪余弦 same_state_cos（越高簇越紧）')
    ax.set_ylabel('有效秩 erank')
    ax.set_title('(a) 视觉潜相图：抗噪余弦 vs 有效秩\n实心圆=从零 scratch，空心三角=对比晶种 seeded')
    handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=c, markersize=7, label=k)
               for k, c in C_REG.items()]
    ax.legend(handles=handles, fontsize=8, ncol=2, loc='upper left')

    ax = axes[0, 1]
    for reg in sorted(set(r['reg'] for r in rows)):
        for proto, mk in [('scratch', 'o'), ('seeded', '^')]:
            rs = [r for r in rows if r['reg'] == reg and r['proto'] == proto]
            ax.scatter([r['z_readout'] for r in rs], [r['plan_succ'] for r in rs],
                       s=48, marker=mk, color=C_REG.get(reg, '#333'), alpha=0.8,
                       facecolors=C_REG.get(reg, '#333') if proto == 'scratch' else 'none',
                       linewidths=1.3)
    ax.set_xlabel('81 状态线性读出 z_readout')
    ax.set_ylabel('闭环 MPC 规划成功率 plan_succ')
    ax.set_title('(b) 线性读出率 vs 闭环 MPC 规划成功率\n（随机基线=1/81；读出率与规划率无需 1:1 对应）')
    ax.axvline(1/81, color='gray', ls=':', lw=1)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    regs = sorted(set(r['reg'] for r in rows))
    ks = [3, 9, 27, 81]
    width = 0.18
    x = np.arange(len(ks))
    for i, reg in enumerate(regs):
        vals = []
        for k in ks:
            vals.append(sum(1 for r in rows if r['reg'] == reg and abs(r['k_topo'] - k) <= max(1, 0.05 * k)))
        ax.bar(x + (i - (len(regs) - 1) / 2) * (0.8 / max(len(regs), 1)), vals, width=0.8 / max(len(regs), 1),
               color=C_REG.get(reg, '#333'), label=reg)
    ax.set_xticks(x)
    ax.set_xticklabels(['3', '9', '27', '81'])
    ax.set_xlabel('拓扑簇数 k_topo（对应 3^m 量子化平台）')
    ax.set_ylabel('模型数（落在该平台 ±5% 内）')
    ax.set_title('(c) k_topo 在 3^m 上的聚集情况')
    ax.legend(fontsize=7.5, ncol=3)

    ax = axes[1, 1]
    # Show track trajectories averaged over seeds for key targets
    key_targets = [('hard_nce', 3.0), ('hard_nce', 0.1), ('sigreg', 0.1), ('sigreg', 0.3), ('mom2', 0.03), ('bare', 0.0)]
    for reg, w in key_targets:
        for proto, ls in [('scratch', '-'), ('seeded', '--')]:
            rs = [r for r in rows if r['reg'] == reg and r['w'] == w and r['proto'] == proto]
            if not rs:
                continue
            # align by track fraction position
            npts = min(len(r['track']) for r in rs)
            xs = [rs[0]['track'][j]['step'] for j in range(npts)]
            ys = [np.mean([r['track'][j]['z_readout'] for r in rs]) for j in range(npts)]
            ax.plot(xs, ys, ls=ls, marker='o', markersize=3.5, lw=1.4,
                    color=C_REG.get(reg, '#333'), label=f'{reg} {w} {"seed" if proto == "seeded" else "zero"}')
    ax.set_xlabel('训练步数 step')
    ax.set_ylabel('中途快速读出 quick_track z_readout')
    ax.set_title('(d) 训练过程读出曲线（实线=从零，虚线=晶种预热后切回原目标）')
    ax.legend(fontsize=6.8, ncol=2)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / 'vfig1_visual_phase_map.png', bbox_inches='tight')
    plt.close(fig)

    # ---- Figure V2: nucleation paired effect & group representation ----
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10))
    pairs = summ['paired_seeded_vs_scratch']

    ax = axes[0, 0]
    labels = [f"{p['reg']} {p['w']}" for p in pairs]
    x = np.arange(len(pairs))
    ax.bar(x - 0.2, [p['z_readout_scratch'] for p in pairs], width=0.4, label='从零 scratch', color='#8da0cb')
    ax.bar(x + 0.2, [p['z_readout_seeded'] for p in pairs], width=0.4, label='晶种 seeded', color='#fc8d62')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5, rotation=35, ha='right')
    ax.set_ylabel('平均 81 状态线性读出')
    ax.set_title('(a) 对比晶种预热对读出率的影响（3 种子配对均值）')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis='y')

    ax = axes[0, 1]
    ax.bar(x - 0.2, [p['plan_succ_scratch'] for p in pairs], width=0.4, label='从零 scratch', color='#8da0cb')
    ax.bar(x + 0.2, [p['plan_succ_seeded'] for p in pairs], width=0.4, label='晶种 seeded', color='#fc8d62')
    for i, p in enumerate(pairs):
        if p.get('plan_succ_t_p') is not None and p['plan_succ_t_p'] < 0.1:
            sig = '*' if p['plan_succ_t_p'] < 0.05 else '.'
            ax.text(x[i], max(p['plan_succ_scratch'], p['plan_succ_seeded']) + 0.02, sig, ha='center', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5, rotation=35, ha='right')
    ax.set_ylabel('平均闭环 MPC 规划成功率')
    ax.set_title('(b) 对比晶种预热对规划成功率的影响（* p<0.05, . p<0.1）')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis='y')

    ax = axes[1, 0]
    for reg in sorted(set(r['reg'] for r in rows)):
        rs = [r for r in rows if r['reg'] == reg]
        ax.scatter([r['g_overlap'] for r in rs], [r['angle_dev_deg'] for r in rs],
                   s=50, color=C_REG.get(reg, '#333'), alpha=0.85, edgecolors='k', linewidths=0.4,
                   label=reg if reg not in ax.get_legend_handles_labels()[1] else '')
    ax.axvline(0.1, color='gray', ls='--', lw=1)
    ax.axhline(10.0, color='gray', ls='--', lw=1)
    ax.set_xlabel('四因子 2D 子空间重叠度 g_overlap（越低越正交）')
    ax.set_ylabel('偏离 120° 的平均绝对角偏差（越低越等边）')
    ax.set_title('(c) 群表示几何：子空间正交性 vs 等边三角形偏差')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)

    ax = axes[1, 1]
    for reg in sorted(set(r['reg'] for r in rows)):
        rs = [r for r in rows if r['reg'] == reg]
        ax.scatter([r['erank_centroid'] for r in rs], [r['g_add_r2'] for r in rs],
                   s=50, color=C_REG.get(reg, '#333'), alpha=0.85, edgecolors='k', linewidths=0.4)
    ax.axhline(0.99, color='gray', ls='--', lw=1)
    ax.axvline(8.0, color='gray', ls='--', lw=1)
    ax.set_title('(d) 可加分解 R² vs 质心有效秩（理想晶相在 x≈8 且 y≈1 处）')
    ax.set_xlabel('质心有效秩 erank_centroid（虚线 = 理想内禀维度 8）')
    ax.set_ylabel('因子可加分解 R² g_add_r2')
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_dir / 'vfig2_nucleation_and_geometry.png', bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default=str(ROOT / 'results' / 'visual_phase' / 'visual_phase_expanded_cuda.json'))
    ap.add_argument('--out-json', default=None)
    ap.add_argument('--fig-dir', default=str(ROOT / 'results' / 'visual_phase_figures'))
    args = ap.parse_args()
    p = Path(args.json)
    rows = json.loads(p.read_text(encoding='utf-8'))
    summ = summarize(rows)
    out_json = Path(args.out_json) if args.out_json else p.parent / 'visual_phase_summary.json'
    out_json.write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding='utf-8')
    make_figures(rows, summ, Path(args.fig_dir))
    print(f'Summarized {summ["n_rows"]} rows -> {out_json}')
    print(f'Figures saved to {args.fig_dir}')
    # Print compact console table
    print(f"\n{'reg':<10}{'w':<6}{'proto':<9}{'read':<8}{'plan':<8}{'cos':<8}{'erank':<8}{'kt':<6}{'ari':<7}{'adev':<6}{'phase'}")
    for s in summ['summary']:
        print(f"{s['reg']:<10}{s['w']:<6}{s['proto']:<9}{s['z_readout_mean']:<8.3f}{s['plan_succ_mean']:<8.3f}"
              f"{s['same_state_cos_mean']:<8.3f}{s['erank_mean']:<8.2f}{s['k_topo_mean']:<6.1f}"
              f"{s['km_ari_mean']:<7.3f}{s['angle_dev_deg_mean']:<6.1f}{'/'.join(sorted(set(s['phases'])))}")


if __name__ == '__main__':
    main()
