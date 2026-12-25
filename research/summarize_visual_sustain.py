"""Summarize visual sustain (remanence / annealing) and critical nucleation sweeps.

Outputs:
  results/visual_phase/visual_sustain_summary.json
  results/visual_phase_figures/vfig3_remanence_sustain.png
  results/visual_phase_figures/vfig4_critical_nucleation.png (if bare nucleation rows exist)
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'results' / 'visual_phase'
FIG_DIR = ROOT / 'results' / 'visual_phase_figures'

plt.rcParams['font.family'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 9.5
plt.rcParams['axes.titlesize'] = 10.5
plt.rcParams['figure.dpi'] = 150

SRC_LABEL = {
    'hard_nce_w3.0_seeded_s0': '晶种3.0结晶晶体\n(起点 plan=0.61, k≈24)',
    'hard_nce_w3.0_scratch_s0': '硬对比3.0半晶体\n(起点 plan=0.08, k≈11)',
    'sigreg_w0.1_scratch_s1': 'SigReg悬浮液\n(起点 plan=0.84, k≈2)',
}
SRC_SHORT = {
    'hard_nce_w3.0_seeded_s0': '晶种晶体',
    'hard_nce_w3.0_scratch_s0': '半晶体',
    'sigreg_w0.1_scratch_s1': '悬浮液',
}
REG_COLOR = {'bare': '#2b8cbe', 'sigreg': '#d62728', 'hard_nce': '#1f77b4'}


def load_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8')) if Path(p).exists() else []


def group_sustain(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r['from_tag'], r['reg'], r['w'])].append(r)
    out = []
    for (src, reg, w), rs in sorted(g.items()):
        out.append({
            'from_tag': src, 'reg': reg, 'w': w, 'n': len(rs),
            'read_mean': round(float(np.mean([x['z_readout'] for x in rs])), 4),
            'read_std': round(float(np.std([x['z_readout'] for x in rs])), 4),
            'plan_mean': round(float(np.mean([x['plan_succ'] for x in rs])), 4),
            'cos_mean': round(float(np.mean([x['same_state_cos'] for x in rs])), 4),
            'erank_mean': round(float(np.mean([x['erank'] for x in rs])), 3),
            'kt_mean': round(float(np.mean([x['k_topo'] for x in rs])), 2),
            'ov_mean': round(float(np.mean([x['g_overlap'] for x in rs])), 4),
            'adev_mean': round(float(np.mean([x['angle_dev_deg'] for x in rs])), 2),
        })
    return out


def group_nucleation(rows, reg):
    g = defaultdict(list)
    for r in rows:
        if r['reg'] == reg:
            g[r['t_seed']].append(r)
    out = []
    for ts in sorted(g):
        rs = g[ts]
        out.append({
            't_seed': ts, 'n': len(rs),
            'read_mean': round(float(np.mean([x['z_readout'] for x in rs])), 4),
            'read_std': round(float(np.std([x['z_readout'] for x in rs])), 4),
            'plan_mean': round(float(np.mean([x['plan_succ'] for x in rs])), 4),
            'plan_std': round(float(np.std([x['plan_succ'] for x in rs])), 4),
            'cos_mean': round(float(np.mean([x['same_state_cos'] for x in rs])), 4),
            'kt_mean': round(float(np.mean([x['k_topo'] for x in rs])), 2),
        })
    return out


def plot_sustain(rows, summ_rows, exp_by_tag):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    srcs = ['hard_nce_w3.0_seeded_s0', 'hard_nce_w3.0_scratch_s0', 'sigreg_w0.1_scratch_s1']
    tgts = [('bare', 0.0), ('sigreg', 0.03), ('sigreg', 0.1)]
    tlabels = ['纯预测 bare w=0\n(撤掉防塌正则)', 'SigReg 0.03', 'SigReg 0.1']
    colors = ['#2b8cbe', '#ef6548', '#d7301f']

    # (a) plan success before -> after
    ax = axes[0, 0]
    x = np.arange(len(srcs))
    w = 0.2
    ax.bar(x - 1.5 * w, [exp_by_tag[s]['plan_succ'] for s in srcs], width=w,
           color='#bbbbbb', edgecolor='k', linewidth=0.5, label='处理前起点')
    for j, (t, c, lab) in enumerate(zip(tgts, colors, tlabels)):
        vals = [next(s for s in summ_rows if s['from_tag'] == src and s['reg'] == t[0] and s['w'] == t[1])['plan_mean'] for src in srcs]
        ax.bar(x + (j - 0.5) * w, vals, width=w, color=c, label=lab.replace('\n', ' '))
    ax.set_xticks(x)
    ax.set_xticklabels([SRC_LABEL[s] for s in srcs], fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel('闭环 MPC 规划成功率')
    ax.set_title('(a) 剩磁检验：继续训练 3000 步后的规划能力\n纯预测 bare w=0 让晶体的规划率达到 100%')
    ax.legend(fontsize=7.5, loc='upper right')
    ax.grid(alpha=0.25, axis='y')

    # (b) k_topo before -> after
    ax = axes[0, 1]
    ax.bar(x - 1.5 * w, [exp_by_tag[s]['k_topo'] for s in srcs], width=w,
           color='#bbbbbb', edgecolor='k', linewidth=0.5, label='处理前起点')
    for j, (t, c, lab) in enumerate(zip(tgts, colors, tlabels)):
        vals = [next(s for s in summ_rows if s['from_tag'] == src and s['reg'] == t[0] and s['w'] == t[1])['kt_mean'] for src in srcs]
        ax.bar(x + (j - 0.5) * w, vals, width=w, color=c, label=t[0])
    for yv in [3, 9, 27, 81]:
        ax.axhline(yv, color='gray', ls=':', lw=0.9)
    ax.text(2.45, 81, '81=3⁴ 满晶格', va='bottom', ha='right', fontsize=8, color='gray')
    ax.set_xticks(x)
    ax.set_xticklabels([SRC_LABEL[s] for s in srcs], fontsize=8)
    ax.set_ylabel('拓扑簇数 k_topo')
    ax.set_title('(b) 潜空间离散化拓扑簇数（虚线=3^m 晶格平台）\n纯预测收敛到 ~81 满晶格，SigReg 熔回 ~2 簇')
    ax.grid(alpha=0.25, axis='y')

    # (c) track readout curves for best crystal source
    ax = axes[1, 0]
    for (reg, wt), c, lab in zip(tgts, colors, ['bare w=0 (纯预测)', 'sigreg 0.03', 'sigreg 0.1']):
        rs = [r for r in rows if r['from_tag'] == srcs[0] and r['reg'] == reg and r['w'] == wt]
        base = exp_by_tag[srcs[0]]['z_readout']
        npts = min(len(r['track']) for r in rs)
        xs = [0] + [rs[0]['track'][j]['step'] for j in range(npts)]
        ys = [base] + [float(np.mean([r['track'][j]['z_readout'] for r in rs])) for j in range(npts)]
        ax.plot(xs, ys, '-o', color=c, lw=1.8, markersize=4, label=lab)
    ax.set_xlabel('继续训练步数 step（0 = 载入 checkpoint 时刻）')
    ax.set_ylabel('中途快速读出 z_readout')
    ax.set_title(f'(c) 从最优晶体继续训练的读出轨迹\n起点 0.806，纯预测下单调上升，SigReg 下横盘')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # (d) view invariance cos vs erank after sustain
    ax = axes[1, 1]
    for src in srcs:
        for j, (reg, wt) in enumerate(tgts):
            m = next(s for s in summ_rows if s['from_tag'] == src and s['reg'] == reg and s['w'] == wt)
            ax.scatter([m['erank_mean']], [m['cos_mean']], s=90, color=colors[j], marker='o' if src != srcs[2] else '^', alpha=0.85, edgecolors='k')
    ax.scatter([exp_by_tag[srcs[0]]['erank']], [exp_by_tag[srcs[0]]['same_state_cos']], s=160, facecolors='none', edgecolors='k', linewidths=2, label='起点：最优晶体')
    ax.scatter([exp_by_tag[srcs[2]]['erank']], [exp_by_tag[srcs[2]]['same_state_cos']], s=160, facecolors='none', edgecolors='r', marker='^', linewidths=2, label='起点：悬浮液')
    for reg, c, lab in [('bare', colors[0], '转纯预测 bare w=0'), ('sigreg', colors[2], '转 SigReg（熔化）')]:
        ax.scatter([], [], color=c, s=80, label=lab)
    ax.axhline(0.95, color='gray', ls='--', lw=0.9)
    ax.set_xlabel('潜空间有效秩 erank')
    ax.set_ylabel('同状态抗噪余弦 same_state_cos')
    ax.set_title('(d) 相状态分布：晶体 → 纯预测右下紧致晶相\nSigReg 将晶体重塑为右上高秩松散悬浮相')
    ax.legend(fontsize=7.5, loc='center right')
    ax.grid(alpha=0.25)

    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / 'vfig3_remanence_sustain.png', bbox_inches='tight')
    plt.close(fig)


def plot_nucleation(nuc_rows, out_json):
    g_bare = group_nucleation(nuc_rows, 'bare')
    if not g_bare:
        return
    # Exclude ts=0 from 'seeded' curve only when plotting; ts=0 is scratch baseline (note: different random seed offset for contrastive phase irrelevant)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    ts = [d['t_seed'] for d in g_bare]

    for ax, key, title, ylab in [
        (axes[0, 0], 'read_mean', '(a) 切向纯预测 bare w=0：读出率随晶种长度的变化', '81 状态线性读出 z_readout'),
        (axes[0, 1], 'plan_mean', '(b) 切向纯预测 bare w=0：规划成功率随晶种长度的变化', '闭环 MPC 规划成功率'),
    ]:
        ax.errorbar(range(len(ts)), [d[key] for d in g_bare],
                    yerr=[d['read_std' if key == 'read_mean' else 'plan_std'] for d in g_bare],
                    fmt='o-', color='#2b8cbe', lw=2, capsize=4, label='晶种预热后切向 bare w=0')
        ax.set_xticks(range(len(ts)))
        ax.set_xticklabels([str(t) for t in ts])
        ax.set_xlabel('对比晶种预热步数 t_seed（总预算固定 3000 步）')
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc='lower right' if key == 'read_mean' else 'upper left')

    # (c) kt and cos into bare w=0
    ax = axes[1, 0]
    ax.plot(range(len(ts)), [d['kt_mean'] for d in g_bare], 's-', color='#2b8cbe', lw=2, label='k_topo（拓扑簇数）')
    for yv in [3, 9, 27, 81]:
        ax.axhline(yv, color='gray', ls=':', lw=0.8)
    ax.set_yscale('log')
    ax.set_yticks([1, 3, 9, 27, 81])
    ax.set_yticklabels(['1', '3', '9', '27', '81'])
    ax.set_xticks(range(len(ts)))
    ax.set_xticklabels([str(t) for t in ts])
    ax.set_xlabel('对比晶种预热步数 t_seed')
    ax.set_ylabel('拓扑簇数 k_topo（对数轴）')
    ax2 = ax.twinx()
    ax2.plot(range(len(ts)), [d['cos_mean'] for d in g_bare], '^--', color='#e6550d', lw=1.6, label='same_state_cos')
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel('same_state_cos', color='#e6550d')
    ax.set_title('(c) 晶格平台随预热长度的跃迁（蓝=簇数，橙=抗噪余弦）')
    ax.grid(alpha=0.2)

    # (d) contrast with nucleation into SigReg
    ax = axes[1, 1]
    for reg, wt, c in [('bare', 0.0, '#2b8cbe'), ('sigreg', 0.1, '#d62728'), ('sigreg', 0.03, '#fb6a4a')]:
        src_rows = [r for r in nuc_rows if r['reg'] == reg and abs(r['w'] - wt) < 1e-9]
        g = group_nucleation(src_rows, reg)
        gmap = {d['t_seed']: d for d in g}
        ts_use = sorted(gmap.keys())
        ax.plot(ts_use, [gmap[t]['plan_mean'] for t in ts_use], 'o-', color=c, lw=1.8,
                label=f'终目标 {reg} {wt}')
    ax.set_xscale('symlog', linthresh=50)
    ax.set_xticks([0, 50, 100, 200, 400, 800, 1500])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel('对比晶种预热步数 t_seed（对数刻度）')
    ax.set_ylabel('闭环 MPC 规划成功率')
    ax.set_title('(d) 纯预测 vs SigReg 终目标的规划曲线\n（注：本组预热均为 w=1.0、总预算固定 3000 步）')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / 'vfig4_critical_nucleation.png', bbox_inches='tight')
    plt.close(fig)


def main():
    sus = load_json(OUT_DIR / 'visual_sustain_cuda.json')
    nuc = load_json(OUT_DIR / 'visual_nucleation_cuda.json')
    exp = {r['tag']: r for r in load_json(OUT_DIR / 'visual_phase_expanded_cuda.json')}
    summ_sus = group_sustain(sus)
    out = {
        'sustain_groups': summ_sus,
        'nucleation_into_bare': group_nucleation(nuc, 'bare'),
        'nucleation_into_sigreg_01': group_nucleation([r for r in nuc if r['reg'] == 'sigreg' and r['w'] == 0.1], 'sigreg'),
        'nucleation_into_sigreg_003': group_nucleation([r for r in nuc if r['reg'] == 'sigreg' and r['w'] == 0.03], 'sigreg'),
    }
    (OUT_DIR / 'visual_sustain_summary.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    plot_sustain(sus, summ_sus, exp)
    plot_nucleation(nuc, None)
    print('Saved sustain summary and figures ->', OUT_DIR / 'visual_sustain_summary.json', FIG_DIR)


if __name__ == '__main__':
    main()
