# 详细测试数据与机制说明

本文档汇总 JEPA Engine 在合成基准环境与图像基线上的详细测试数据、训练公式和复现入口。项目概览见 [`README.md`](../README.md)。

## 1. 测试环境与评价指标

- **合成基准环境**（`research/dynamics/mode_gate_phase_transition.py`）：3 组不同尺度的耦合摆锤动力学叠加 8 个离散隐藏模态（调制摆锤角频率，信号幅度参数记为 `beta`），外加高能量平滑背景干扰信号（代码中称为 decoy）与白噪声、脉冲噪声，经 128×128 正交矩阵投影为 128 维观测。`beta` 越小代表隐藏模态信号越微弱。
- **训练约束**：除明确标注的初始低干扰训练窗口实验外，背景干扰（decoy）在全部训练步内保持满功率输入，观测数据不做删改，训练损失不含对比学习项或方差正则项，训练过程不读取模态标签 `M`。
- **评价指标**：
  - `linM`：潜空间特征的线性探针（ridge 回归）模态分类准确率，前一半样本拟合、后一半样本测试，随机基线为 0.125。
  - `ARI`：潜空间特征 KMeans（8 簇）聚类结果与真实模态标签的调整兰德指数，1.0 代表完全对应。
  - `R²_D`：潜空间特征对背景干扰信号的线性还原决定系数，用于验证模型同时保留了背景信号的信息。

## 2. 纯预测自举与编码器消融

前置归一化残差编码器（`PreLNResEnc`，定义于 `research/bootstrap/arch_endogenous_v1.py`）由输入投影与 2 个残差块组成：

```python
h = inp(x)
h = h + F.silu(l1(n1(h)))
h = h + F.silu(l2(n2(h)))
z = out(h)
```

在强干扰满功率输入、`EMA=0.99`、4000 步训练、64 维潜空间的条件下，编码器结构对模态学习的影响如下（`fp_arch_res_vs_ln.json`）：

| 编码器结构（脚本变体名） | 潜空间维度 | beta=0.05（linM / ARI） | beta=0.1（linM / ARI） |
|---|---:|---|---|
| 普通 MLP（`plainMLP_outLN`） | 32 / 64 | 0.12 / 0.00 | 0.12 / 0.00 |
| 仅 LayerNorm 后置（`LN_only_noRes_post`） | 32 / 64 | 0.12 / 0.00 | 0.12 / 0.00 |
| 仅 LayerNorm 前置（`LN_only_noRes_pre`） | 32 / 64 | 0.12 / 0.00 | 0.12 / 0.00 |
| 仅残差直连（`res_only_noLN`） | 64 | 0.91 / 0.78 | 0.99 / 0.95 |
| 残差 + 后置 LN（`res_LN_post`） | 64 | 0.95 / 0.85 | 0.99 / 0.98 |
| 残差直连 + 前置 LayerNorm（`res_LN_pre`，PreLNResEnc） | 64 | 0.95 / 0.90 | 0.99 / 0.99 |

残差骨架上的目标编码器动量系数存在干净平台区间（`fp_arch_mid_ema_plateau.json`）：实测 `EMA = 0.98 ~ 0.995` 时模态聚类稳定（`beta=0.05` 平均 `ARI` 约 0.78，`beta=0.1` 约 0.98）；`EMA` 升至 `0.997` 时 `ARI` 开始回落，升至 `0.999` 时离散簇消失（`ARI≈0`）而 `linM` 仍保持较高数值。而在无残差普通 MLP 骨架上，`EMA` 需提高到 `0.999 ~ 0.9995` 区间才能成簇（见 [`laws_and_hypotheses.md`](laws_and_hypotheses.md) L2）。

## 3. `U_dual` 双通路残差编码器详细测试

### 3.1 结构配置

`U_dual`（`research/bootstrap/ultimate_res_jepa.py` 中的 `UltimateResJEPA`）将输入拆分为两条残差支路：

- 瞬时支路 `trunk_r`：处理当前观测 `x_t`（128 维）。
- 历史支路 `trunk_c`：处理过去 8 帧拼接 `x_{t-1} ... x_{t-8}`（1024 维）。
- 融合方式：`z = trunk_r(x_t) + trunk_c(hist)`，维度 `dz=64`，隐藏层宽度 `256`，各含 2 个前置 LayerNorm 残差块。
- 训练参数（所有信号档位共用一组固定值）：预测视野 `hor=4`，目标编码器 `EMA=0.99`，AdamW 学习率 `1.5e-3`，权重衰减 `1e-4`，batch size 128，梯度裁剪 2.0，损失函数为纯 MSE。

### 3.2 跨随机世界测试结果

随机世界通过更换观测投影矩阵、大背景干扰轨迹与摆锤初始相位生成（`world_seed = 4242 / 777 / 888`），每格运行初始化种子 `0 / 1 / 2 / 3`。

| beta | 训练步数 T | 测试规模 | 平均 linM（最低 linM） | 平均 ARI（最低 ARI） | 平均 R²_D |
|---|---:|---:|---:|---:|---:|
| 0.10 | 4,000 | 3 世界 × 4 种子 = 12 | 0.993（0.989） | 0.987（0.977） | 0.992 |
| 0.05 | 4,000 | 3 世界 × 4 种子 = 12 | 0.975（0.945） | 0.903（0.745） | 0.992 |
| 0.03 | 8,000 | 3 世界 × 4 种子 = 12 | 0.953（0.912） | 0.664（0.389） | 0.979 |
| 0.02 | 16,000 | 2 世界 × 4 种子 = 8（世界 4242、777） | 0.922（0.898） | 0.751（0.714） | 0.966 |

`beta=0.02` 分世界均值：世界 4242 平均 `linM=0.930`（单种子区间 0.929~0.934）、平均 `ARI=0.760`；世界 777 平均 `linM=0.913`、平均 `ARI=0.743`。

原始数据文件：`results/first_principles/ultimate_grid.json`。

### 3.3 多滞后输入与多视野预测对照

在单支路残差编码器上拼接 4 帧（`t, t-8, t-16, t-24`），配合同时预测未来 `[1, 4, 16, 64]` 步特征的纯 MSE 损失（`lr=2.5e-3, weight_decay=0.0, EMA=0.99`），4 种子测试结果为（`ws_part_final4_0.json`）：

| 信号条件 | 训练步数 | 平均 linM | 平均 ARI |
|---|---:|---:|---:|
| beta=0.02，世界 4242 | 16,000 | 0.860（0.851~0.868） | 0.718（0.666~0.751） |
| beta=0.03，世界 4242 | 8,000 | 0.939 | 0.888 |
| beta=0.03，世界 777 | 8,000 | 0.900 | 0.728 |

两类测试共同表明，多滞后观测输入能够显著提升微弱模态信号的可读性。

## 4. 长时程几何漂移与自校准参考模块

### 4.1 自校准参考模块公式

自校准参考模块在训练中后期启用，内部维护一个参数冻结的参考编码器 `enc_ref`：

```
L_total = L_pred + λ · MSE(z · R, enc_ref(x))
```

`R` 为正交矩阵，每 200 步在固定探针样本上通过 SVD 求解：`z^T · za = U Σ V^T`，令 `R = U · V^T`。该设计允许潜空间特征相对参考快照做整体正交旋转，同时对簇内半径扩张与簇间结构松散施加约束。

### 4.2 10 万步对照数据（`U_dual`，beta=0.05，n=4 均值）

自校准组自第 8,000 步起启用（`λ=0.03`），参考快照取自第 8,000 步编码器。

| 训练步数 | 无自校准 linM | 无自校准 ARI | 有自校准 linM | 有自校准 ARI |
|---:|---:|---:|---:|---:|
| 4,000 | 0.983 | 0.969 | 0.983 | 0.969 |
| 8,000 | 0.985 | 0.942 | 0.985 | 0.942 |
| 16,000 | 0.982 | 0.960 | 0.984 | 0.963 |
| 32,000 | 0.979 | 0.776 | 0.980 | 0.914 |
| 60,000 | 0.968 | 0.445 | 0.981 | 0.922 |
| 100,000 | 0.948 | 0.206 | 0.982 | 0.901 |

100,000 步时，无自校准组 4 个种子的 ARI 分别为 `0.376 / 0.062 / 0.364 / 0.023`；有自校准组分别为 `0.949 / 0.957 / 0.849 / 0.851`。特征相对第 8000 步快照的 CKA 相似度，无自校准组降至 0.39，有自校准组保持在 0.89。数据文件：`ultimate_drift_a.json`、`ultimate_drift_noanc_metrics.json`。

### 4.3 单支路残差编码器 6 万步独立对照（`ad_results.json`）

`beta=0.05`、训练 60,000 步（`PreLNResEnc`）：

| 自校准方案 | 样本数 n | 平均 linM | 平均 ARI | CKA | 簇紧致度指标（越小越紧） | 特征尺度比 |
|---|---:|---:|---:|---:|---:|---:|
| 无自校准 | 3 | 0.938 | 0.597 | 0.444 | 1.463 | 2.36 |
| Procrustes 参考模块（λ=0.05） | 3 | 0.953 | 0.881 | 0.966 | 0.517 | 0.99 |
| 直接参考模块（λ=0.03） | 3 | 0.955 | 0.859 | 0.937 | 0.593 | 1.00 |
| 闭环 PI 控制 λ 调节 | 2 | 0.954 | 0.877 | 0.961 | 0.530 | 1.00 |

启用时机对结果有影响：在 `beta=0.02`（世界 4242、T=16000）下若于第 8000 步过早建立参考快照，个别种子的簇结构尚未收敛。对比同世界未开启自校准的基线（平均 `linM=0.930, ARI=0.759`），下锚组前 4 种子平均 `ARI=0.630`，`ultimate_weak_anchor.json` 中全部 8 次记录合并平均 `ARI=0.521`（区间 0.236～0.741），而 `linM` 平均仍保持在 **0.920**。因此建议参考快照在簇紧致度收敛后建立。

## 5. 外部干扰强度突变测试

`research/bootstrap/main_shock_drift.py`（`beta=0.05`，n=3）：

- 第 4000 步将背景干扰振幅从 1 倍突增至 3 倍：第 30000 步 `linM` 为 0.95~0.96，`ARI` 为 0.77~0.91。
- 第 4000 步施加 5 倍干扰振幅加 2 倍随机噪声：第 30000 步 `linM` 稳定在 0.66~0.70，保持在随机基线之上。

## 6. 初始低干扰训练窗口定律

允许前 `W` 步使用去除背景干扰的训练信号，第 `W+1` 步起恢复完整输入。在 7 个 `beta` 档位、`T = 2000 / 4000 / 8000` 及 `W = 0 ~ 1000` 细网格上测试后得到：

- 半饱和窗口经验公式：`W_half ≈ 0.0765 × beta^(-1.97)`（平均拟合相对误差 14.1%），指数接近 2，近似形式为 `W_half ≈ 0.069 / beta²`。
- 留出点验证：未参与拟合的 `beta=0.025` 预测 `W_half=110` 步，实测 117.7 步（误差约 6%）；`W_gain_80` 在留出点 `beta=0.07` 预测 25.9 步，实测 23.0 步（误差约 11%）。
- 窗口长度由绝对步数 `W` 决定：总步数 `T` 从 2000 增至 8000 时，最佳窗口步数基本不变（`beta=0.02` 时均为 700~800 步），占比 `W/T` 随之下降。
- 全程在去除干扰的环境下训练（`W=T`）的模型，回到满干扰输入测试时 `linM` 降至约 0.49；经过初始窗口后在满干扰下继续训练的模型 `linM` 保持在 0.95 以上。

相关文件：`fp_window_law_scan.json`、`fp_window_law_summary.json`、`fp_window_law_fit.png`。

## 7. 图像与多模态基线

- MNIST CNN-JEPA 基线（`research/vision/real_image_jepa_cnn.py`）：17.7 万参数卷积编码器，自监督预训练（默认 20 轮）后冻结编码器做线性探测：
  - 1 万标签样本拟合探针：准确率 **95.21%**（`results/real_mnist_cnn_jepa.json`，随机初始化编码器对照为 91.29%）。
  - 全部 6 万训练样本拟合探针：准确率 **95.88%**（`results/real_mnist_cnn_jepa_full_probe.json`）。
  - 继续训练至 30 轮后 1 万样本探针：准确率 **96.28%**（`results/real_mnist_cnn_jepa_30ep.json`）。
- 多模态包 `warpjepa` 支持视觉、文本、音频、视频编码器配置化组合，配置与早期研究报告见 [`technical-report.md`](technical-report.md) 与 [`../configs/`](../configs/)。
- 完整本地复现步骤、单包原始数据解压与确定性世界重建方法见 [`docs/reproduction.md`](reproduction.md)。

---

## 8. 全部实验图表与机制说明

本节收录项目生成的全部 26 张结果图（25 张 PNG 与 1 张 SVG，原始文件位于仓库 `results/` 目录下）。第 2～6 节为纯 MSE + EMA 残差自举主线；第 8.4～8.6 节包含早期机制探索、物理相图与动作规划对照实验，各图说明中已标明对应实验背景。

### 8.1 `U_dual` 架构测试与自校准模块

![U_dual 跨信号档位测试](../results/first_principles/fp_ultimate_arch_benchmark.png)

`U_dual` 在固定超参数下跨信号强度 `beta` 的线性探针准确率 `linM` 与聚类纯度 `ARI` 曲线，阴影带为不同初始化种子的最低～最高区间。数据来源：`ultimate_grid.json`、`ws_part_final4_0.json`。

![长时程漂移与自校准](../results/first_principles/fp_drift_self_correction.png)

四联图：左上为 10 万步训练中 `ARI` 与 `linM` 随步数变化（无自校准时 `linM` 维持在 0.948 而 `ARI` 降至 0.206）；右上为相对第 8000 步参考快照的 CKA 相似度与特征尺度比；左下为单支路 6 万步独立自校准对照；右下为背景干扰振幅中途放大至 3 倍、5 倍后的抗冲击曲线。数据来源：`ultimate_drift_a.json`、`ultimate_drift_noanc_metrics.json`、`ad_results.json`、`main_shock_drift.json`。

### 8.2 残差编码器自举与结构消融

![前置归一化残差编码器结构](../results/first_principles/fp_arch_v2_structure.png)

`PreLNResEnc` 前置 LayerNorm 残差编码器结构示意：输入投影后串联 2 个带残差直连的 Pre-LN 块，再映射至 64 维潜空间。脚本：`research/bootstrap/plot_arch_optimization.py`。

![编码器结构消融](../results/first_principles/fp_arch_optimization.png)

结构消融结果：单独加 LayerNorm（无残差）时 `linM` 锁死在约 0.12；加入残差直连后无需人为干预背景干扰即可成簇，前置 LayerNorm 进一步提升聚类纯度。数据来源：`fp_arch_skel_truth.json`、`fp_arch_res_vs_ln.json`、`fp_final_res_jepa_verify.json`、`fp_slow_teacher_followup.json`。

![纯预测自举结晶主图](../results/first_principles/fp_bootstrap_nucleation_master.png)

自举结晶机制总览：慢 EMA 惯性自举、初始低干扰窗口训练以及双窗口对照训练的内部状态轨迹。数据来源：`fp_traces_real.json`、`fp_window_dual_eval.json`。脚本：`research/bootstrap/plot_nucleation_master.py`。

![内生自举成核曲线](../results/first_principles/fp_endogenous_nucleation.png)

内生自举成核扫描：普通 MLP 骨架下目标编码器动量系数 `EMA` 与 `linM` / `ARI` 的关系，展示先线性可读性上升、后簇边界形成的两阶段成核过程，以及 `EMA=1.0` 完全冻结目标编码器的对照。数据来源：`fp_intrinsic_nucleation_scan.json`、`fp_slow_teacher_followup.json`、`fp_frozen_teacher_control.json`。脚本：`research/bootstrap/plot_endogenous_nucleation.py`。

### 8.3 相变门槛、窗口定律与状态解剖

![隐藏模态调制相变](../results/first_principles/fp_mode_gate_transition.png)

隐藏模态信号强度 `beta` 与马尔可夫驻留概率 `stay_prob` 的双门控扫描结果：单帧直接耦合与跨帧历史上下文下的可学习性分布。数据来源：`fp_mode_gate_transition.json`。脚本：`research/dynamics/summarize_gate_transition.py`。

![S4000 机制对比](../results/first_principles/fp_phase_s4000.png)

S4000 测试网格下 35 组标签自由机制的骨架恢复率（`R2_S`，蓝条）与隐藏 8 模态线性探针准确率（红条，基线 0.125）排名，右图为 `R2_S` 与 `linM` 的相平面散点。属于引入残差自举之前的早期机制筛选数据。数据来源：`fp_results_s4000.json`、`fp_summary_s4000.json`。

![初始低干扰训练窗口解剖](../results/first_principles/fp_window_dissection.png)

初始低干扰窗口期前 600 步（每 25 步记录一次）内部表征动力学解剖：特征方向对齐、簇内尺度收缩与后续满干扰测试保持率的时间关系。数据来源：`fp_window_dissection.json`。脚本：`research/bootstrap/plot_window_dissection.py`。

![窗口定律经验公式拟合](../results/first_principles/fp_window_law_fit.png)

半饱和窗口长度 `W_half` 随 `beta` 变化的拟合曲线 `W_half ≈ 0.0765 · beta^(-1.97)`，以及窗口绝对步数与训练总步数 `T` 的解耦关系（绝对步数恒定，占比 `W/T` 变化）。数据来源：`fp_window_law_scan.json`、`fp_window_law_summary.json`。脚本：`research/bootstrap/analyze_window_law.py`。

### 8.4 早期探索机制边界探测

以下 3 张图记录残差自举方案确立之前的探索性机制筛选实验（包含 Pauli 排斥、InfoNCE、停止梯度、冻结随机目标等非纯 MSE 对照组），用于展示在纯 MSE 残差方案之前各类机制的背景干扰束缚问题。

![第一性原理机制汇总](../results/first_principles/fp_master_top.png)

早期第一性原理候选机制汇总排名：对比 8 模态线性准确率 `lin_M`（红）与连续物理骨架还原度 `R2_S`（蓝），纯 MSE 基线（`B0_bare_h1` 等）的模态准确率贴近 0.125 随机基线。数据来源：`results/first_principles/` 下对应实验 JSON 汇总（`fp_master_summary.json`）。脚本：`research/dynamics/summarize_fp_master.py`。

![干扰束缚相平面](../results/first_principles/fp_decoy_escape_phase.png)

早期候选机制在“背景干扰编码度 `R²_decoy`（横轴）— 隐藏模态识别率 `linM`（纵轴）”相平面上的分布：裸纯 MSE（`Bare MSE`）与 InfoNCE 落在右下角高干扰束缚区，当时测试的弱方向加权与 Pauli 排斥组合进入了左侧低 `R²_decoy` 区，但结构复杂且后续被更简洁的残差直连 + 慢 EMA/残差自举路线取代。

![边界探测实验](../results/first_principles/fp_boundary_probes.png)

五类边界探测机制（正交/保守预测、停止梯度、冻结随机目标、低秩线性预测、时间箭头盲测/多尺度）在背景干扰顺序编码度与模态发现率上的散点分布，展示单纯关闭或扰动背景信息路径无法同时恢复模态与物理骨架。数据来源：`fp_boundary_probes.json`。脚本：`research/dynamics/summarize_boundary.py`。

### 8.5 动作物理世界与早期相图系列

![动作物理世界 v2](../results/first_principles/fp_action_physics_v2.png)

受迫耦合摆锤动作世界（RK4 积分、力矩动作）中不同预测机制与动作条件下的骨架还原和离散模态学习对照。数据来源：`fp_action_physics_v2.json`。脚本：`research/dynamics/summarize_action_v2.py`。

![恢复力与相图](../results/phase_figures/fig1_restoring_force_and_phase_diagram.png)

早期双稳态潜空间物理实验（SADL/INTACT 机制复现阶段）：潜空间恢复力曲线与失稳相图，说明纯预测目标下坍缩与结构保持的临界条件。脚本：`research/physics/plot_jepa_phases.py`。

![四相潜空间几何](../results/phase_figures/fig2_four_phases_latent_geometry.png)

早期潜空间四种几何相（坍缩、扩散、流形缠绕、离散结晶）的特征分布可视化对照。脚本：`research/physics/plot_jepa_phases.py`。

![群表示与 3M 判据](../results/phase_figures/fig3_group_representation_and_3m.png)

群表示论视角下的潜空间对称性与早期分组机制指标可视化。脚本：`research/physics/plot_jepa_phases.py`。

![成核滞后与维持](../results/phase_figures/fig4_nucleation_hysteresis_sustain.png)

潜空间结构成核的滞后回线与撤去外加强制项后的自维持测试曲线。脚本：`research/physics/plot_jepa_phases.py`。

![盲测验证与高斯对照](../results/phase_figures/fig5_blind_validation_and_gauss_control.png)

盲测验证集与高斯各向同性对照环境下的相变稳定性测试。脚本：`research/physics/plot_jepa_phases.py`。

### 8.6 视觉动力学相图与动作规划基线对照

![视觉相图总览](../results/visual_phase_figures/vfig1_visual_phase_map.png)

带视觉输入的耦合动力学世界在 `beta` × 其他动力学参数平面上的相图扫描，颜色代表模态恢复指标。数据来源：`results/visual_phase/`。脚本：`research/physics/summarize_visual_phase.py`。

![视觉自举与几何](../results/visual_phase_figures/vfig2_nucleation_and_geometry.png)

视觉动力学输入下的自举过程与潜空间几何指标演化。数据来源：`results/visual_phase/`。脚本：`research/physics/summarize_visual_phase.py`。

![余辉维持测试](../results/visual_phase_figures/vfig3_remanence_sustain.png)

撤去外部结构干预后的潜空间余辉（remanence）与结构维持曲线。脚本：`research/physics/summarize_visual_sustain.py`。

![临界成核曲线](../results/visual_phase_figures/vfig4_critical_nucleation.png)

临界点附近不同初始条件下的成核概率与临界步数分布。脚本：`research/physics/summarize_visual_sustain.py`。

![业界成熟配方粗筛](../results/visual_industry/industry_fig.png)

动作条件规划（MPC）任务上的业界成熟防坍缩配方对照（RTX 4060 + CUDA Graph 单进程加速）：对比 SwAV Sinkhorn 等分、DeepSeek ALFLB（零辅助损失）、VISReg/LpWM 等配方在粗筛（1600 步）与精跑（3000 步）下的规划成功率与 81 状态聚类 ARI。数据来源：`results/visual_industry/`（`industry_stage1.json`、`industry_stage2.json` 等）。

![业界配方精跑对照](../results/visual_industry/industry_final_fig.png)

动作规划对照实验的最终汇总图：各配方精跑后的规划成功率与晶格聚类结构指标。数据来源：`results/visual_industry/industry_final_showdown.json`、`industry_master_summary.json`。脚本：`research/physics/summarize_industry.py`。

### 8.7 样本效率补充图

![样本效率曲线](../results/cawm/legacy/sample_efficiency.svg)

早期不同训练配置下的样本效率曲线（原始矢量图 `results/cawm/legacy/sample_efficiency.svg`）。
