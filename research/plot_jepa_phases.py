"""Generate multi-panel figures for the v0.7 JEPA latent-phase physics report.

Reads results/jepa_phase_*.json and results/phase_ckpts/*.pt.
Usage:
    python research/plot_jepa_phases.py --results-dir results
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'research'))

# Clean import of model helpers without relying on optional names
from jepa_phase_physics import (  # noqa: E402
    load_model_from_ckpt, make_discrete_world_and_model, step_env,
)

plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['figure.dpi'] = 150

C_REG = {
    'sigreg': '#d62728',
    'hard_nce': '#1f77b4',
    'mom2': '#ff7f0e',
    'vic': '#2ca02c',
    'logdet': '#9467bd',
    'bare': '#555555',
}


def load_json(d, name):
    return json.load(open(os.path.join(d, name)))


def states_81():
    return torch.cartesian_prod(*[torch.arange(3) for _ in range(4)])


@torch.no_grad()
def cloud_for_model(model, world, m_per=16):
    st = states_81()
    s_all = st[:, None, :].expand(81, m_per, 4).reshape(-1, 4)
    z = model.encode(world.obs(s_all)).reshape(len(s_all), -1).numpy()
    return z, s_all.numpy()


def factor_subspace(z, s, fi):
    zbar = z.mean(0)
    v = np.stack([z[s[:, fi] == k].mean(0) - zbar for k in range(3)], 0)
    vc = v - v.mean(0)
    _, _, vt = np.linalg.svd(vc, full_matrices=False)
    return vt[:2].T  # (D, 2)


def fig1_forces_and_phase_diagram(out_dir, results_dir):
    f = load_json(results_dir, 'jepa_phase_forces.json')
    scan = load_json(results_dir, 'jepa_phase_scan_lambda.json')
    c1 = load_json(results_dir, 'jepa_phase_crystal.json')

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10))
    ax = axes[0, 0]
    labels = {
        'sigreg': ('SIGReg (α≈+1)', '#d62728', '-'),
        'mom2': ('光滑二阶矩 mom2 (α=+1)', '#ff7f0e', '--'),
        'vic_hinge_exact': ('精确标准差 hinge (α=0)', '#2ca02c', '-.'),
        'logdet': ('LogDet 协方差屏障 (α=−1)', '#9467bd', ':'),
    }
    for k, (lab, col, ls) in labels.items():
        d = np.array(f[k]['deltas'])
        fl = np.abs(np.array(f[k]['forces']))
        m = (d >= 1e-5) & (d <= 1e-1)
        al = f[k]['alpha'] + 0.0
        ax.loglog(d[m], fl[m], color=col, ls=ls, lw=2.2, label=f"{lab}，拟合 α={al:.2f}")
    ax.set_xlabel('收缩尺度 δ（潜变量半径比例）')
    ax.set_ylabel('广义恢复力 |F(δ)| = |−dL/dδ|')
    ax.set_title('(a) 恢复力临界指数：平滑偶对称正则梯度在坍塌点消失')
    ax.legend(fontsize=8.5, loc='best')
    ax.grid(True, which='both', alpha=0.25)

    regs = ['sigreg', 'mom2', 'vic', 'logdet', 'hard_nce']
    ws = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
    for idx, (metric, title, cmap, vmin, vmax) in enumerate([
        ('z_readout', '(b) 4 因子联合线性读出率（105 次训练均值）', 'viridis', 0, 1),
        ('erank', '(c) 潜空间有效秩 erank：高有效秩≠保留信息', 'plasma', 0, 16),
    ]):
        ax = axes[0, 1] if idx == 0 else axes[1, 0]
        grid = np.zeros((len(regs), len(ws)))
        for i, r in enumerate(regs):
            for j, w in enumerate(ws):
                sub = [x for x in scan if x['reg'] == r and x['w'] == w]
                grid[i, j] = np.mean([x[metric] for x in sub])
        im = ax.imshow(grid, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
        for i in range(len(regs)):
            for j in range(len(ws)):
                val = grid[i, j]
                txt_col = 'white' if (cmap == 'viridis' and val < 0.45) or (cmap == 'plasma' and val < 5) else 'black'
                ax.text(j, i, f'{val:.2f}' if metric == 'z_readout' else f'{val:.1f}',
                        ha='center', va='center', fontsize=8.5, color=txt_col)
        ax.set_xticks(range(len(ws)), [str(w) for w in ws])
        ax.set_yticks(range(len(regs)), regs)
        ax.set_xlabel('防坍塌正则权重 λ（log 网格）')
        ax.set_ylabel('正则类型')
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    ax = axes[1, 1]
    for r in regs + ['bare']:
        sub_s = [x for x in scan if x['reg'] == r]
        sub_c = [x for x in c1 if x['reg'] == r]
        ax.scatter([x['erank'] for x in sub_s], [x['z_readout'] for x in sub_s],
                   c=C_REG[r], alpha=0.55, s=26, edgecolors='none')
        ax.scatter([x['erank'] for x in sub_c], [x['z_readout'] for x in sub_c],
                   c=C_REG[r], marker='*', s=85, edgecolors='k', linewidths=0.4, label=r)
    ax.annotate('P1 高斯噪声流体\n(erank≈15.9 满秩，读出≈6%)', xy=(15.94, 0.08), xytext=(12.6, 0.32),
                arrowprops=dict(arrowstyle='->', color='#d62728'), fontsize=8.5, color='#b22222')
    ax.annotate('P2 离散晶格相\n(erank≈8.05, 读出=1.0)', xy=(8.15, 1.0), xytext=(10.3, 0.78),
                arrowprops=dict(arrowstyle='->', color='#1f77b4'), fontsize=8.5, color='#1f77b4')
    ax.set_xlabel('有效秩 erank')
    ax.set_ylabel('4 因子联合线性读出率')
    ax.set_title('(d) 指标脱钩：圆点=scan(105)，星号=C1(54)，颜色=正则')
    ax.legend(fontsize=8, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.01), framealpha=0.95)
    ax.set_ylim(-0.04, 1.12)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    p = os.path.join(out_dir, 'fig1_restoring_force_and_phase_diagram.png')
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def fig2_four_phases_geometry(out_dir, results_dir, ckpt_dir):
    c1 = load_json(results_dir, 'jepa_phase_crystal.json')

    def pick(reg, w, pred):
        sub = [r for r in c1 if r['reg'] == reg and r['w'] == w]
        return pred(sub)

    specs = [
        ('P0 混叠/子集相', next(r for r in c1 if r['reg'] == 'mom2' and r['w'] == 0.003 and r['seed'] == 0)),
        ('P1 高斯噪声流体相', pick('sigreg', 0.1, lambda s: s[0])),
        ('P3 热悬浮液相', pick('sigreg', 0.01, lambda s: max(s, key=lambda r: r['z_readout']))),
        ('P2 离散晶格相', pick('hard_nce', 1.0, lambda s: s[0])),
    ]
    cols = ['#e41a1c', '#377eb8', '#4daf4a']
    fig, axes = plt.subplots(3, 4, figsize=(16.5, 11.5))
    for j, (pname, row) in enumerate(specs):
        world, model = load_model_from_ckpt(row['reg'], row['w'], row['seed'], ckpt_dir)
        z, s = cloud_for_model(model, world, m_per=16)
        for fi in (0, 1):
            ax = axes[fi, j]
            B = factor_subspace(z, s, fi)
            proj = (z - z.mean(0)) @ B
            for k in range(3):
                m = s[:, fi] == k
                ax.scatter(proj[m, 0], proj[m, 1], s=10, c=cols[k], alpha=0.45, edgecolors='none')
            ax.set_aspect('equal', adjustable='box')
            ax.margins(0.15)
            ax.set_title(f'{pname}\n投影到因子 {fi} 的潜子空间 (等比例, 颜色=真实因子{fi})', fontsize=9.5)
            ax.set_xticks([]); ax.set_yticks([])
            if fi == 0:
                ax.text(0.02, 0.97, f"读出 {row['z_readout']:.2f} | 规划 {row['plan_succ']:.2f}\n"
                                    f"erank {row['erank']:.2f} | cos {row['same_state_cos']:.2f}",
                        transform=ax.transAxes, va='top', fontsize=8.5,
                        bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.85, ec='0.7'))

        # Betti-0 curve
        ax = axes[2, j]
        Z = linkage(pdist(z.astype(np.float64)), method='single')
        md = Z[:, 2]
        ths = np.geomspace(max(np.percentile(md, 30), 1e-5), md.max() * 1.1, 300)
        ks = [len(np.unique(fcluster(Z, t=t, criterion='distance'))) for t in ths]
        ax.loglog(ths, ks, color=C_REG[row['reg']], lw=2)
        ax.axhline(row['k_topo'], color='k', ls='--', lw=1, alpha=0.6)
        ax.set_xlabel('合并距离阈值 ε (log 尺度)')
        ax.set_ylabel('连通簇数 β₀(ε) (log 纵轴)')
        ax.set_ylim(0.8, 1200)
        ax.set_title(f"Betti-0 平台：k_topo={row['k_topo']}，宽度={row['topo_width']:.2f}\n"
                     f"KMeans ARI={row['km_ari']:.3f}", fontsize=9.5)
        ax.grid(True, which='both', alpha=0.2)

    handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=c, markersize=8, label=f'因子值 {k}') for k, c in enumerate(cols)]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.005))
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    p = os.path.join(out_dir, 'fig2_four_phases_latent_geometry.png')
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def fig3_group_representation_and_3m(out_dir, results_dir, ckpt_dir):
    c1 = load_json(results_dir, 'jepa_phase_crystal.json')
    mlp = load_json(results_dir, 'jepa_phase_mlp_group.json')

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.8))

    # (a) k_topo wide vs narrow stem plot on log x scale
    ax = axes[0, 0]
    from collections import Counter
    wc = Counter(r['k_topo'] for r in c1 if r['topo_width'] >= 0.3)
    nc = Counter(r['k_topo'] for r in c1 if r['topo_width'] < 0.3)
    ks_all = sorted(set(wc) | set(nc))
    for k in ks_all:
        ax.plot([k, k], [0, nc.get(k, 0)], color='gray', lw=5, alpha=0.45)
    for k in ks_all:
        ax.plot([k, k], [0, wc.get(k, 0)], color='#1f77b4', lw=3, alpha=0.95)
    ax.scatter(ks_all, [nc.get(k, 0) for k in ks_all], color='gray', s=30, zorder=5, label='窄平台 (width < 0.3)')
    ax.scatter(ks_all, [wc.get(k, 0) for k in ks_all], color='#1f77b4', s=38, zorder=6, label='宽平台 (width ≥ 0.3)')
    for k, sup in [(3, '¹'), (9, '²'), (27, '³'), (81, '⁴')]:
        ax.axvline(k, color='#d62728', ls='--', lw=1.2)
        ax.text(k, 10.8, f'3{sup}={k}', color='#d62728', fontsize=9.5, fontweight='bold', ha='center')
    ax.set_xscale('log')
    ax.set_xlim(0.8, 110)
    ax.set_ylim(0, 12.2)
    ax.set_xticks([1, 3, 9, 27, 81], ['1', '3', '9', '27', '81'])
    ax.set_xlabel('Betti-0 主平台簇数 k_topo（对数横轴）')
    ax.set_ylabel('模型个数')
    ax.set_title('(a) 拓扑簇数量子化：宽平台 20/21 聚在 {3,9,27,81}\n(Fisher 精确检验 p=9.3×10⁻⁸)')
    ax.legend(fontsize=8.5, loc='center right')

    # (b) Subspace overlap matrices hard_nce vs sigreg/bare
    for ax, (reg, w, title) in zip([axes[0, 1], axes[0, 2]], [
        ('hard_nce', 1.0, '(b) P2 晶格：4 个因子子空间两两正交'),
        ('bare', 0.0, '(c) 纯 MSE 坍塌 (bare)：子空间严重重叠'),
    ]):
        r0 = next(r for r in c1 if r['reg'] == reg and r['w'] == w and r['seed'] == 0)
        world, model = load_model_from_ckpt(reg, w, 0, ckpt_dir)
        st = states_81()
        s_all = st[:, None, :].expand(81, 24, 4).reshape(-1, 4)
        with torch.no_grad():
            Z = model.encode(world.obs(s_all), target=True).reshape(81, 24, -1).mean(1).numpy()
        zbar = Z.mean(0)
        projs = []
        for i in range(4):
            vi = np.stack([Z[st[:, i] == k].mean(0) - zbar for k in range(3)], 0)
            vc = vi - vi.mean(0)
            _, _, vt = np.linalg.svd(vc, full_matrices=False)
            projs.append(vt[:2].T @ vt[:2])
        ov = np.array([[np.trace(projs[i] @ projs[j]) / 2.0 for j in range(4)] for i in range(4)])
        im = ax.imshow(ov, cmap='Reds', vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f'{ov[i, j]:.4f}', ha='center', va='center', fontsize=10,
                        color='white' if ov[i, j] > 0.55 else 'black',
                        fontweight='bold' if ov[i, j] > 0.55 else 'normal')
        ax.set_xticks(range(4), [f'F{i}' for i in range(4)])
        ax.set_yticks(range(4), [f'F{i}' for i in range(4)])
        ax.set_title(title + f'\n(seed=0，角度标准差={r0["g_angle_std"]:.2f}°)', fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)

    # (d) Factor-0 centroids in their 2D subspace: 3 states of factor 0 averaged over other factors
    ax = axes[1, 0]
    world, model = load_model_from_ckpt('hard_nce', 1.0, 0, ckpt_dir)
    z, s = cloud_for_model(model, world, m_per=24)
    B0 = factor_subspace(z, s, 0)
    st = states_81()
    # factor means projected
    fm = np.array([(z[s[:, 0] == k].mean(0) - z.mean(0)) for k in range(3)])
    fp = fm @ B0
    ang0 = np.degrees(np.arctan2(fp[:, 1], fp[:, 0]))
    ax.scatter(fp[:, 0], fp[:, 1], s=180, c=['#e41a1c', '#377eb8', '#4daf4a'], zorder=5, edgecolors='k')
    for k in range(3):
        ax.text(fp[k, 0] * 1.32, fp[k, 1] * 1.32, f'因子0={k}', ha='center', fontsize=10, fontweight='bold')
        ax.plot([0, fp[k, 0] * 1.25], [0, fp[k, 1] * 1.25], 'k-', alpha=0.25)
    ax.margins(0.25)
    for a, b in [(0, 1), (1, 2), (0, 2)]:
        ax.plot([fp[a, 0], fp[b, 0]], [fp[a, 1], fp[b, 1]], '--', color='gray')
    ax.set_aspect('equal')
    ax.set_title('(d) C₃ 二维不可约表示：每个因子 3 点构成等边三角形\n(4 个正交平面，对称角 120°)')
    ax.axis('off')

    # (e) Eigenvalues of 4 transition maps in 8D centroid subspace
    ax = axes[1, 1]
    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(theta), np.sin(theta), 'k--', lw=1)
    markers = {0: 'o', 1: 's', 2: '^', 3: 'd'}
    mcols = {0: '#e41a1c', 1: '#377eb8', 2: '#4daf4a', 3: '#984ea3'}
    s_next_all = []
    st = states_81()
    s_all = st[:, None, :].expand(81, 16, 4).reshape(-1, 4)
    with torch.no_grad():
        Z = model.encode(world.obs(s_all), target=True).reshape(81, 16, -1).mean(1).numpy()
    zbar = Z.mean(0)
    _, _, vt8 = np.linalg.svd(Z - zbar, full_matrices=False)
    B8 = vt8[:8].T
    Z8 = (Z - zbar) @ B8
    for j in range(4):
        a = torch.zeros(4); a[j] = 1.0
        s_next = step_env(st, a.repeat(81).view(81, 4))
        sn_all = s_next[:, None, :].expand(81, 16, 4).reshape(-1, 4)
        with torch.no_grad():
            Zn = model.encode(world.obs(sn_all), target=True).reshape(81, 16, -1).mean(1).numpy()
        M, *_ = np.linalg.lstsq(Z8, (Zn - zbar) @ B8, rcond=None)
        eig = np.linalg.eigvals(M)
        ax.scatter(eig.real, eig.imag, marker=markers[j], s=65, color=mcols[j], alpha=0.85, label=f'作用 a_{j} (+1 动作)')
    ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25)
    ax.set_aspect('equal')
    ax.set_xlabel('特征值实部'); ax.set_ylabel('特征值虚部')
    ax.set_title('(e) 转移算子谱：单位圆上的单位根（模≈1.000）')
    ax.legend(fontsize=8, loc='upper left')

    # (f) Nonlinear MLP encoder control
    ax = axes[1, 2]
    labels_m, ovl, astd, rds = [], [], [], []
    for reg, w, cname in [('hard_nce', 1.0, 'MLP hard_nce'), ('vic', 0.3, 'MLP vic'), ('sigreg', 0.03, 'MLP sigreg')]:
        sub = [r for r in mlp if r['reg'] == reg and r['w'] == w]
        labels_m.append(f'{reg}\nw={w}')
        ovl.append(np.mean([r['subspace_overlap_mean'] for r in sub]))
        astd.append(np.mean([r['angle_std'] for r in sub]))
        rds.append(np.mean([r['z_readout'] for r in sub]))
    x = np.arange(len(labels_m))
    b1 = ax.bar(x - 0.25, ovl, width=0.25, color='#1f77b4', label='子空间平均重叠 (越低越正交)')
    ax2 = ax.twinx()
    b2 = ax2.bar(x, astd, width=0.25, color='#ff7f0e', label='120° 角度标准差 (°)')
    b3 = ax.bar(x + 0.25, rds, width=0.25, color='#2ca02c', alpha=0.75, label='线性读出率')
    ax.set_xticks(x, labels_m)
    ax.set_ylabel('子空间重叠 / 读出率')
    ax2.set_ylabel('角度标准差 (°)')
    ax.set_title('(f) 非线性 MLP 编码器对照（无末层归一化，3 种子均值）\n子空间正交与读出同步涌现，排除线性编码器平庸恒等式')
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc='upper right')

    fig.tight_layout()
    p = os.path.join(out_dir, 'fig3_group_representation_and_3m.png')
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def fig4_nucleation_hysteresis_sustain(out_dir, results_dir):
    S = load_json(results_dir, 'jepa_phase_summary.json')
    hyst = load_json(results_dir, 'jepa_phase_hysteresis.json')
    res = load_json(results_dir, 'jepa_phase_rescue.json')
    c1 = load_json(results_dir, 'jepa_phase_crystal.json')
    sus = load_json(results_dir, 'jepa_phase_sustain.json')

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10))

    # (a) Nucleation curve for sigreg w0.1 & mom2 w0.003
    ax = axes[0, 0]
    for key, col, lab in [('sigreg_w0.1', '#d62728', '目标 sigreg λ=0.1'), ('mom2_w0.003', '#ff7f0e', '目标 mom2 λ=0.003')]:
        arr = S['nucleation_curve'][key]
        ts = [x['t_seed'] for x in arr]
        ax.plot(ts, [x['z_readout'] for x in arr], '-o', color=col, lw=2, label=f'{lab} 读出')
        ax.plot(ts, [x['plan_succ'] for x in arr], '--s', color=col, lw=1.6, alpha=0.75, label=f'{lab} 规划')
    ax.set_xlabel('对比晶种预热步数 T_seed（hard_nce λ=1 预热后切回原目标）')
    ax.set_ylabel('再训 800 步后的读出 / 规划')
    ax.set_ylim(0, 1.05)
    ax.set_title('(a) 临界晶核曲线：仅改变预热时长，最终目标与 λ 完全不变')
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, alpha=0.25)

    # (b) Self-unlearning vs nucleated persistence
    ax = axes[0, 1]
    for tag, col in [('mom2_w0.003', '#ff7f0e'), ('vic_w0.003', '#2ca02c'), ('sigreg_w0.1', '#d62728')]:
        cv = S['persistence_curves'][tag]['fresh']
        ax.plot([c['step'] for c in cv], [c['z_readout'] for c in cv], '-o', ms=3.5, color=col,
                label=f'从零训练 {tag}')
    # Add nucleated sigreg mean curve from raw persistence json
    pers = load_json(results_dir, 'jepa_phase_persistence.json')
    nuc_sig = [r for r in pers if r['mode'] == 'nucleated' and r['reg'] == 'sigreg']
    steps_n = [h['step'] for h in nuc_sig[0]['hist']]
    mean_n_r = [np.mean([next(h['z_readout'] for h in r['hist'] if h['step'] == st) for r in nuc_sig]) for st in steps_n]
    ax.plot(steps_n, mean_n_r, '-^', ms=5, lw=2.5, color='#1f77b4', label='晶种预热后 sigreg λ=0.1（自维持）')
    ax.annotate('自遗忘：第500步读出 0.94\n到第4000步跌至 0.07', xy=(3950, 0.075), xytext=(1600, 0.44),
                arrowprops=dict(arrowstyle='->', color='#ff7f0e'), fontsize=8.5, color='#b25900',
                bbox=dict(boxstyle='round,pad=0.25', fc='white', alpha=0.9, ec='none'))
    ax.set_xlabel('训练步数（横轴为该目标累计步数）')
    ax.set_ylabel('4 因子联合线性读出率')
    ax.set_ylim(0, 1.26)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title('(b) 自监督自遗忘 vs 晶种成核后的长期自持')
    ax.legend(fontsize=8, loc='upper left', ncol=2)
    ax.grid(True, alpha=0.25)

    # (c) Hysteresis loop dwell=800 mom2 & vic
    ax = axes[0, 2]
    ws_grid = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    for reg, col in [('mom2', '#ff7f0e'), ('vic', '#2ca02c')]:
        loops = [h for h in hyst if h['reg'] == reg and h['dwell'] == 800]
        up_m, dn_m = [], []
        for w in ws_grid:
            ups = [next(s['z_readout'] for s in lp['stages'] if s['branch'] == 'up' and s['w'] == w) for lp in loops]
            dns = [next(s['z_readout'] for s in lp['stages'] if s['branch'] == 'down' and s['w'] == w) for lp in loops]
            up_m.append(np.mean(ups)); dn_m.append(np.mean(dns))
        ax.semilogx(ws_grid, up_m, '-o', color=col, lw=2, label=f'{reg} 升支 (w: 0.001→1)')
        ax.semilogx(ws_grid, dn_m, '--s', color=col, lw=2, label=f'{reg} 降支 (w: 1→0.001)')
    ax.set_xlabel('正则权重 λ（同一 λ 上升经过 vs 下降经过）')
    ax.set_ylabel('该阶段读出率')
    ax.set_title('(c) 磁滞回线（驻留 ΔT=800 步）：降支牢牢钉在 100%')
    ax.legend(fontsize=8, loc='center left')
    ax.grid(True, which='both', alpha=0.25)

    # (d) Mean hysteresis gap dwell 200 vs 800
    ax = axes[1, 0]
    regs_h = ['sigreg', 'mom2', 'vic', 'logdet', 'hard_nce']
    g200 = [S['hysteresis'][f'{r}_dwell200']['mean_gap'] for r in regs_h]
    g800 = [S['hysteresis'][f'{r}_dwell800']['mean_gap'] for r in regs_h]
    x = np.arange(len(regs_h))
    ax.bar(x - 0.18, g200, width=0.36, color='#9ecae1', label='驻留 200 步')
    ax.bar(x + 0.18, g800, width=0.36, color='#d62728', label='驻留 800 步')
    ax.set_xticks(x, regs_h, rotation=20)
    ax.set_ylabel('升/降支读出平均绝对差 |up − down|')
    ax.set_title('(d) 回线宽度随驻留时间暴涨：动力学俘获而非噪声')
    ax.legend(fontsize=8.5)

    # (e) Sustain vs from-scratch at same target
    ax = axes[1, 1]
    sus_keys = [('bare', 0.0), ('mom2', 0.003), ('vic', 0.003), ('sigreg', 0.003), ('sigreg', 0.01)]
    sx, from_s, seed_s = [], [], []
    for reg, w in sus_keys:
        sub_s = [r for r in sus if r['reg'] == reg and r['w'] == w]
        seed_s.append(np.mean([r['hist'][-1]['z_readout'] for r in sub_s]))
        sub_c = [r for r in c1 if r['reg'] == reg and r['w'] == w]
        from_s.append(np.mean([r['z_readout'] for r in sub_c]))
        sx.append(f'{reg}\n{w}')
    xs = np.arange(len(sx))
    ax.bar(xs - 0.18, from_s, width=0.36, color='#bbbbbb', label='从零直接训该目标 (1500–4000步)')
    ax.bar(xs + 0.18, seed_s, width=0.36, color='#2ca02c', label='晶格预结晶后切到该目标 (3000步)')
    ax.set_xticks(xs, sx, fontsize=8)
    ax.set_ylabel('读出率')
    ax.set_ylim(0, 1.12)
    ax.set_title('(e) 自维持“剩磁”：λ_sustain≈0（纯 MSE bare 也 100% 保持晶格）')
    ax.legend(fontsize=7.5, loc='upper right')

    # (f) Rescue protocols on deep trapped models
    ax = axes[1, 2]
    protos = ['control_none', 'ema_sync', 'weight_noise', 'enc_reset_keepcell', 'reg_off_detour', 'catalytic_nce_50', 'catalytic_nce_200']
    pr_labels = ['原目标\n继续训', 'EMA\n同步', '权重加噪', '重置编码器\n保留预测器', '关掉正则\n200步绕行', '对比催化\n50步', '对比催化\n200步']
    # Specifically for sigreg w0.1 deadlocked starts
    r_mean, p_mean = [], []
    for pr in protos:
        sub = [r for r in res if r['proto'] == pr and r['reg'] == 'sigreg' and r['w'] == 0.1]
        r_mean.append(np.mean([r['z_readout'] for r in sub]))
        p_mean.append(np.mean([r['plan_succ'] for r in sub]))
    xp = np.arange(len(protos))
    ax.bar(xp - 0.18, r_mean, width=0.36, color='#1f77b4', label='线性读出')
    ax.bar(xp + 0.18, p_mean, width=0.36, color='#ff7f0e', label='MPC 规划')
    ax.set_xticks(xp, pr_labels, fontsize=7.5)
    ax.set_ylabel('救援后指标（sigreg λ=0.1 死锁起点）')
    ax.set_title('(f) 救援对照：重置/同步/绕行不如对比晶种催化')
    ax.legend(fontsize=8)
    ax.grid(True, axis='y', alpha=0.2)

    fig.tight_layout()
    p = os.path.join(out_dir, 'fig4_nucleation_hysteresis_sustain.png')
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def fig5_blind_and_gauss(out_dir, results_dir):
    S = load_json(results_dir, 'jepa_phase_summary.json')
    blind = load_json(results_dir, 'jepa_phase_blind_val.json')

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10))

    # (a) Blind sigreg readout trajectories
    ax = axes[0, 0]
    for proto, col, lab in [('from_scratch', '#888888', '从零直接训原目标 (sigreg λ=0.1)'),
                            ('seeded_200', '#1f77b4', '200步对比晶种预热 + 原目标 (同算力)')]:
        rows = [r for r in blind if r['reg'] == 'sigreg' and r['proto'] == proto]
        for r in rows:
            ax.plot([h['step'] for h in r['hist']], [h['z_readout'] for h in r['hist']], '-', color=col, alpha=0.18, lw=1)
        steps = [1000, 2000, 3000]
        ms = [np.mean([next(h['z_readout'] for h in r['hist'] if h['step'] == st) for r in rows]) for st in steps]
        ss = [np.std([next(h['z_readout'] for h in r['hist'] if h['step'] == st) for r in rows]) for st in steps]
        ax.errorbar(steps, ms, yerr=ss, fmt='-o', color=col, lw=2.5, capsize=4, label=lab)
    ax.set_xlabel('总训练步数（全新 Q∈{992,993}，全新种子 {5,6,7}）')
    ax.set_ylabel('线性读出率')
    ax.set_title('(a) 盲测 sigreg λ=0.1 读出：3000 步时 6/6 配对胜出\nWilcoxon p=0.031，配对 t 检验 p=0.00043')
    ax.legend(fontsize=8.5, loc='upper left')
    ax.grid(True, alpha=0.25)

    # (b) Blind sigreg planning
    ax = axes[0, 1]
    for proto, col, lab in [('from_scratch', '#888888', '从零训练规划'), ('seeded_200', '#d62728', '晶种预热后规划')]:
        rows = [r for r in blind if r['reg'] == 'sigreg' and r['proto'] == proto]
        steps = [1000, 2000, 3000]
        ms = [np.mean([next(h['plan_succ'] for h in r['hist'] if h['step'] == st) for r in rows]) for st in steps]
        ss = [np.std([next(h['plan_succ'] for h in r['hist'] if h['step'] == st) for r in rows]) for st in steps]
        ax.errorbar(steps, ms, yerr=ss, fmt='-s', color=col, lw=2.5, capsize=4, label=lab)
    ax.axhline(S['policy_baselines']['discrete_random_action']['plan_succ'], color='k', ls=':', label='随机动作策略 (~7.6%)')
    ax.set_xlabel('总训练步数（盲测分布外环境）')
    ax.set_ylabel('闭环 MPC 目标到达率')
    ax.set_ylim(0, 0.95)
    ax.set_title('(b) 盲测 sigreg λ=0.1 规划：等总步数下约 3 倍提升\n(0.237 → 0.709，6/6 配对胜出，p_t=1e-5)')
    ax.legend(fontsize=8.5, loc='upper left')
    ax.grid(True, alpha=0.25)

    # (c) Blind vic w0.5 honest mixed picture at steps 1000 and 3000
    ax = axes[1, 0]
    bv = S['blind_val']['vic_w0.5']
    x = np.arange(4)
    labels = ['1000步 读出', '1000步 规划', '3000步 读出', '3000步 规划']
    scr = [bv['step1000']['readout']['scratch_mean'], bv['step1000']['plan']['scratch_mean'],
           bv['step3000']['readout']['scratch_mean'], bv['step3000']['plan']['scratch_mean']]
    sdd = [bv['step1000']['readout']['seeded_mean'], bv['step1000']['plan']['seeded_mean'],
           bv['step3000']['readout']['seeded_mean'], bv['step3000']['plan']['seeded_mean']]
    ax.bar(x - 0.18, scr, width=0.36, color='#999999', label='从零训练')
    ax.bar(x + 0.18, sdd, width=0.36, color='#2ca02c', label='200步晶种预热')
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel('均值')
    ax.set_title('(d) 边界诚实呈现：vic λ=0.5 早期加速显著 (1000步 6/6 胜)，\n但 3000 步时从零基线本身也收敛 (胜率不显著)')
    ax.legend(fontsize=8.5)

    # (d) Gaussian continuous world control: prior-symmetry matching
    ax = axes[1, 1]
    gw = S['gauss_world']
    regs = ['sigreg', 'hard_nce', 'mom2', 'vic', 'logdet']
    ws = [0.01, 0.1, 0.5]
    for reg in regs:
        r2s = [next(r['r2_state'] for r in gw if r['reg'] == reg and r['w'] == w) for w in ws]
        ax.semilogx(ws, r2s, '-o', color=C_REG[reg], lw=2, label=f'{reg} 连续高斯世界 R²')
    ax.set_xlabel('正则权重 λ')
    ax.set_ylabel('连续状态线性恢复 R²（高斯世界）')
    ax.set_ylim(0.5, 1.03)
    ax.set_title('(e) 先验–对称性匹配对照：在连续高斯世界里 SIGReg 恢复 R²=0.998\n而它在离散 81 态世界的 w≥0.1 读出仅 ~0.06–0.09')
    ax.legend(fontsize=7.5, loc='lower left', ncol=2)
    ax.grid(True, which='both', alpha=0.25)

    # Reorder so titles match (c)/(d) cleanly: swap title labels (c)<->(d) by setting correct title on axes[1,0]
    axes[1, 0].set_title('(c) 边界诚实呈现：vic λ=0.5 早期加速显著 (1000步 6/6 胜)，\n但 3000 步时从零基线本身也收敛 (胜率不显著)')
    axes[1, 1].set_title('(d) 先验–对称性匹配对照：连续高斯世界里 SIGReg R²=0.998，\n而离散 81 态世界里 w≥0.1 读出仅 ~0.06–0.09')

    fig.tight_layout()
    p = os.path.join(out_dir, 'fig5_blind_validation_and_gauss_control.png')
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', default=os.path.join(ROOT, 'results'))
    ap.add_argument('--ckpt-dir', default=None)
    ap.add_argument('--out-dir', default=None)
    args = ap.parse_args()
    ckpt_dir = args.ckpt_dir or os.path.join(args.results_dir, 'phase_ckpts')
    out_dir = args.out_dir or os.path.join(args.results_dir, 'phase_figures')
    os.makedirs(out_dir, exist_ok=True)
    ps = [
        fig1_forces_and_phase_diagram(out_dir, args.results_dir),
        fig2_four_phases_geometry(out_dir, args.results_dir, ckpt_dir),
        fig3_group_representation_and_3m(out_dir, args.results_dir, ckpt_dir),
        fig4_nucleation_hysteresis_sustain(out_dir, args.results_dir),
        fig5_blind_and_gauss(out_dir, args.results_dir),
    ]
    for p in ps:
        print('saved', p)


if __name__ == '__main__':
    main()
