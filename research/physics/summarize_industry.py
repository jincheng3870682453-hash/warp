"""Summarize and plot two-stage industry-recipe benchmark results (reliable metrics).

Note: topo_lindemann's k_topo is a local-neighborhood heuristic that can report
k~3 even when KMeans(k=81) ARI == 1.0 (all 81 true states perfectly separated on
a torus manifold). We therefore rank and plot by plan_succ, KMeans ARI (k=81),
and 81-way linear readout.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

FAM_COLORS = {
    'orig': '#1f77b4',
    'ref': '#4c78a8',
    'base': '#777777',
    'B_alflb': '#2ca02c',
    'C_reg': '#9467bd',
    'A_swav': '#d62728',
    'A+B_hybrid': '#ff7f0e',
}


def load_rows(d):
    rows = []
    for fn in ['industry_stage2.json', 'industry_extra.json', 'industry_final_showdown.json']:
        p = d / fn
        if p.exists():
            rows.extend(json.loads(p.read_text(encoding='utf-8')))
    agg = collections.defaultdict(list)
    for r in rows:
        agg[r['tag']].append(r)
    summary = []
    for tag, rs in agg.items():
        summary.append(dict(
            tag=tag, family=rs[0]['family'], n=len(rs),
            plan_mean=round(float(np.mean([x['plan_succ'] for x in rs])), 4),
            plan_std=round(float(np.std([x['plan_succ'] for x in rs])), 4),
            read_mean=round(float(np.mean([x['z_readout'] for x in rs])), 4),
            ari_mean=round(float(np.mean([x['km_ari'] for x in rs])), 4),
            ari_perfect=sum(x['km_ari'] >= 0.99 for x in rs),
            plan_perfect=sum(x['plan_succ'] >= 0.99 for x in rs),
            ec_mean=round(float(np.mean([x['erank_centroid'] for x in rs])), 2),
            r2_mean=round(float(np.mean([x['g_add_r2'] for x in rs])), 4),
            ov_mean=round(float(np.mean([x['g_overlap'] for x in rs])), 4),
            adev_mean=round(float(np.mean([x['angle_dev_deg'] for x in rs])), 2),
        ))
    summary.sort(key=lambda s: (s['ari_mean'], s['plan_mean'], s['read_mean']), reverse=True)
    (d / 'industry_master_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='results/visual_industry')
    args = ap.parse_args()
    d = Path(args.dir)
    s1p = d / 'industry_stage1.json'
    s1 = json.loads(s1p.read_text(encoding='utf-8')) if s1p.exists() else []
    summary = load_rows(d)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11.5))
    fig.suptitle('业界成熟配方 vs 原版分段冠军配方：视觉 JEPA 结晶对照（RTX 4060 · CUDA Graph 单进程）',
                 fontsize=14, fontweight='bold')

    # (a) readout vs plan scatter across all full-eval runs colored by family
    ax = axes[0, 0]
    all_r = []
    for fn in ['industry_stage2.json', 'industry_extra.json', 'industry_final_showdown.json']:
        p = d / fn
        if p.exists():
            all_r.extend(json.loads(p.read_text(encoding='utf-8')))
    for fam in sorted(set(r['family'] for r in all_r)):
        rs = [r for r in all_r if r['family'] == fam]
        ax.scatter([r['z_readout'] for r in rs], [r['plan_succ'] for r in rs],
                   c=FAM_COLORS.get(fam, '#888'), s=45, alpha=0.8, label=fam)
    ax.set_xlabel('81 状态线性读出率（1/81 ≈ 0.012 为随机）')
    ax.set_ylabel('闭环 MPC 规划成功率')
    ax.set_title(f'(a) 全部完整评估样本分布（共 {len(all_r)} 次独立训练）')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.2)

    # (b) Original champion protocol milestone bars
    ax = axes[0, 1]
    labels = ['原版冠军链\nhnce w1(300)→w3(2700)\n→bare(3000)',
              'ALFLB 纯预测\n6000步\n(无对比损失)',
              'ALFLB→hnce→bare\n混血(6000+1000+1000)']
    orig_s = next((s for s in summary if s['tag'] == 'orig_champ_300w1_2700w3_3000bare'), None)
    al_s = next((s for s in summary if s['tag'] == 'alflb_slot_u02_6000'), None)
    hy_s = next((s for s in summary if s['tag'] == 'alflb6000_hnce1k_bare1k'), None)
    sel = [s for s in [orig_s, al_s, hy_s] if s]
    x = np.arange(len(sel))
    w = 0.26
    ax.bar(x - w, [s['plan_mean'] for s in sel], width=w, label='规划率', color='#f58518')
    ax.bar(x, [s['ari_mean'] for s in sel], width=w, label='聚类 ARI(k=81)', color='#4c78a8')
    ax.bar(x + w, [s['read_mean'] for s in sel], width=w, label='线性读出率', color='#54a24b')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8, loc='upper right')
    ax.set_title('(b) 三大代表路线横向对比（3 种子均值）')

    # (c) & (d) ranked bars for top protocols
    top = summary[:10]
    y = np.arange(len(top))
    cols = [FAM_COLORS.get(s['family'], '#888') for s in top]
    ax = axes[1, 0]
    ax.barh(y, [s['ari_mean'] for s in top], color=cols, height=0.65)
    for i, s in enumerate(top):
        ax.text(s['ari_mean'] + 0.015, i, f"{s['ari_mean']:.3f} (完美晶格种子 {s['ari_perfect']}/{s['n']})",
                va='center', fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([s['tag'] for s in top], fontsize=8); ax.invert_yaxis()
    ax.set_xlim(0, 1.35); ax.set_xlabel('KMeans 聚类 ARI（k=81，衡量 81 状态是否完全分开）')
    ax.set_title('(c) 各配方 3 种子平均聚类 ARI 与满晶格成功率')
    ax.grid(axis='x', alpha=0.2)

    ax = axes[1, 1]
    ax.barh(y, [s['r2_mean'] for s in top], color=cols, height=0.65, label='可加性 R²')
    for i, s in enumerate(top):
        ax.text(s['r2_mean'] - 0.06, i, f"R²={s['r2_mean']:.3f} 重叠={s['ov_mean']:.3f}", va='center', fontsize=7.5, color='white', fontweight='bold')
    ax.set_yticks(y); ax.set_yticklabels([s['tag'] for s in top], fontsize=8); ax.invert_yaxis()
    ax.set_xlim(0.8, 1.02); ax.set_xlabel('四因子线性可加分解 R²（越接近 1 越呈群直和结构）')
    ax.set_title('(d) 因子几何（区分“记忆晶格”与“群因子晶格”）')
    ax.grid(axis='x', alpha=0.2)

    plt.tight_layout()
    out = d / 'industry_final_fig.png'
    fig.savefig(out, dpi=140)
    print('saved', out)


if __name__ == '__main__':
    main()
