"""Summarize follow-up experiments inspired by public SADL / INTACT / LeWM code."""
import csv, json, os, statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, 'results')
out = []
out.append('# WARP 公开代码跟踪报告（2026-12-18）\n')
out.append('## 1. 查到的公开仓库\n')
out.append('| Repo | 星标 | 语言 | 内容 |\n|---|---:|---|---|')
rows = [
    ('zju3dv/SADL', '378', 'Python', 'SADL 官方 PyTorch 实现：Supply And Demand Loss；含 LeWM/INTACT 训练评测；MIT'),
    ('zju3dv/INTACT-JEPA', '1347', 'Python', 'INTACT：局部意图 + 目标意图共用条件动作预测器，搜索无关控制'),
    ('zju3dv/CLEAR-LeWM', '1', 'Python', 'LeWM 兼容潜世界模型评测套件'),
    ('lucas-maes/le-wm', '4719', 'Python', 'LeWorldModel 官方：从像素端到端训练稳定 JEPA'),
    ('facebookresearch/vjepa2', '5026', 'Python', 'Meta 官方 V-JEPA 2 / 2-AC / 2.1 视频 JEPA'),
    ('hhxpoint/solved-jepa', '16', 'Python', '“solved JEPA”声明跟踪：时间线、结果、图表'),
]
for r in rows:
    out.append('| ' + ' | '.join(r) + ' |')
out.append('\n### 从 SADL / LeWM 源码看到的要点\n')
out.append('- **SIGReg**（`src/model/module.py`）：把 batch 嵌入的随机一维投影与各向同性标准高斯做 Epps–Pulley 特征函数匹配，比单纯协方差白化更强调整个分布形状。')
out.append('- **SADL**（`src/model/collapse_study/regularizers.py`）：带 BatchNorm 的 projector 会减掉 batch 均值，使共享方向上的坍塌对输出正则器和任务损失不可见；SADL 从输出读出 detached demand，再对编码器 H 施加单边 canonical-capacity supply 约束，`q_ch < q_z` 时修正 H。代码默认 `ridge=1e-3, snr=9, bridge_weight=0.09`，并支持多种 free-energy 模式。')
out.append('- **LeWM JEPA**（`jepa.py`）：encoder → projector、action encoder、predictor、pred_proj；rollout 时只用最近 history 自回归，CEM 以预测潜状态到目标潜状态的 MSE 作为代价。核心训练损失依赖外部 `stable-worldmodel`。')
out.append('\n### 从 INTACT 源码/方法文档看到的要点\n')
out.append('- 两种意图共用同一个预测器输入语法：局部意图 `m_local = z_{t+1} - z_t`（两端 attached）和目标意图 `m_goal = sg(z_g) - z_t`（目标 detached）。')
out.append('- 目标函数：`L_forward(JEPA) + λ_reg SIGReg + λ_local NLL(action|z, m_local) + λ_goal NLL(action|z, m_goal)`。')
out.append('- 不是逆动力学单独使用；强调保留 action-recoverable change。')
out.append('\n## 2. 我们实际移植并测试了什么\n')
out.append('移植到本项目（独立重实现，未复制官方训练框架）：`research/cawm/warp_regularizers.py` 中的 SIGReg（Epps–Pulley 随机投影特征函数）、canonical capacity 与单边 SADL-style bridge；以及 `warp_mixed_observation.py` 中的 INTACT-inspired local action head（从 `z_t` 和观测到的潜变化 `Δz` 反推动作，仅用动作标签，不用状态标签）。\n')

files = ['jepa_sigreg_n64.json', 'jepa_reg_more_n64.json', 'jepa_action_n64.json']
records = []
for f in files:
    with open(os.path.join(RES, f), encoding='utf-8') as fh:
        records += json.load(fh)['rows']

out.append('### A. SIGReg / 防坍塌强度（纯 JEPA，K=4 混合观测，N=64，3 种子，线性读出精确率）\n')
out.append('| 变体 | readout exact 均值 ± std | 各粒种子 | latent eff. rank 均值 | gate selectivity 均值 |')
out.append('|---|---:|---|---:|---:|')
mapping = [
    ('bilinear_jepa_sigreg_01', 'SIGReg w=0.1'), ('bilinear_jepa_sigreg_05', 'SIGReg w=0.5'),
    ('bilinear_jepa_sigreg_01_sparse', 'SIGReg w=0.1 + sparse'), ('bilinear_jepa_sigreg_05_sparse', 'SIGReg w=0.5 + sparse'),
    ('bilinear_jepa_sigreg_2', 'SIGReg w=2'), ('bilinear_jepa_sigreg_2_sparse', 'SIGReg w=2 + sparse'),
    ('bilinear_jepa_sigreg_5_sparse', 'SIGReg w=5 + sparse'),
    ('bilinear_jepa_both_max_sparse', 'VICReg 2 + SIGReg 1 + sparse'),
    ('bilinear_jepa_whiten4_sparse', 'VICReg 4 + sparse'),
]
for key, label in mapping:
    rs = [r for r in records if r['model'] == key and r['n_train'] == 64]
    if not rs: continue
    ex = [r['readout_all_exact'] for r in rs]
    out.append(f"| {label} | {st.mean(ex):.3f} ± {(st.stdev(ex) if len(ex)>1 else 0):.3f} | "
               f"{', '.join(f'{v:.3f}' for v in ex)} | {st.mean([r['latent_eff_rank'] for r in rs]):.2f} | "
               f"{st.mean([r['gate_selectivity'] for r in rs]):.2f} |")
out.append('\n**结论（负面）**：SIGReg 单独用明显差于强 VICReg（最好的 SIGReg w=0.1 均值 0.715；w 越大越差，w=2 只剩 0.395），与 VICReg 同用也拖后腿。推测原因：我们把线性编码器压到 12 维去编码 81 个离散 one-hot 状态，其边际本身不是连续各向同性高斯，SIGReg 强行塑形与离散支持冲突。VICReg(whiten=2)+sparse 仍是纯 JEPA 目前最佳：N64 0.946、N128 0.973、N256 1.000。VICReg=4 在 N64 为 0.912，也没有更好。\n')

out.append('### B. INTACT-inspired 本地动作似然辅助头（纯 JEPA，N=64，3 种子）\n')
out.append('| 变体 | readout exact 均值 ± std | 各粒种子 | 参数 | probe specificity | gate selectivity |')
out.append('|---|---:|---|---:|---:|---:|')
mapping2 = [
    ('bilinear_jepa_white_action', 'VICReg2 + action aux w=1'),
    ('bilinear_jepa_white_action_sparse', 'VICReg2 + action aux w=1 + sparse'),
    ('bilinear_jepa_white4_action_sparse', 'VICReg4 + action aux w=1 + sparse'),
    ('bilinear_jepa_action_only', 'VICReg2 + action aux w=2'),
]
for key, label in mapping2:
    rs = [r for r in records if r['model'] == key and r['n_train'] == 64]
    ex = [r['readout_all_exact'] for r in rs]
    out.append(f"| {label} | {st.mean(ex):.3f} ± {(st.stdev(ex) if len(ex)>1 else 0):.3f} | "
               f"{', '.join(f'{v:.3f}' for v in ex)} | {rs[0]['params']} | "
               f"{st.mean([r['specificity'] for r in rs]):.2f} | {st.mean([r['gate_selectivity'] for r in rs]):.2f} |")
out.append('\n**结论（负面/不足）**：动作辅助头能帮助部分种子（0.95），但整体 0.76–0.85，低于不加它的 VICReg2+sparse (0.946)。可能因为离散动作反推任务在潜空间尚未对齐时提供了过早/冲突的梯度；没有复现 INTACT 的 goal 分支和完整 SIGReg+forward+local+goal 目标之前，不能把 INTACT 的结论直接搬过来。\n')

out.append('## 3. 当前判断\n')
out.append('- 公开代码确实存在，而且细节比新闻稿多得多：SADL 不是“又加了个 loss”，核心是防止 projector 掩盖 encoder 上游坍塌；INTACT 不是单纯逆动力学，局部意图和目标意图共用条件动作预测器；LeWM 的 JEPA 是像素 encoder + projector + action encoder + history predictor + CEM 规划。')
out.append('- 在**我们的 12 维线性混合离散玩具**上，直接移植的 SIGReg 和动作辅助头都没有超过强 VICReg 纯 JEPA。下一步如果要严格比较 SADL，需要按官方架构加入 encoder hidden state H + BatchNorm projector Z 并直接跑他们的 training objective；这一步尚未做。')
out.append('- 纯 JEPA 当前可复现的最佳配置仍是：`Bilinear-WARP + EMA target + latent prediction + VICReg whiten=2.0 + action group Lasso=2e-3`，N=256 时 3 种子在 260 个留出组合上后验线性读出 1.000。\n')

md = '\n'.join(out)
with open(os.path.join(RES, 'v04_followup.md'), 'w', encoding='utf-8') as f:
    f.write(md)
with open(os.path.join(RES, 'v04_followup.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['model', 'n_train', 'seed', 'readout_exact', 'eff_rank', 'gate_selectivity', 'params'])
    for r in records:
        w.writerow([r['model'], r['n_train'], r['seed'], r.get('readout_all_exact', ''), r.get('latent_eff_rank', ''), r.get('gate_selectivity', ''), r.get('params', '')])
print(md)
