# CAWM：不靠暴力 scaling 的结构化世界模型（理论 + 最小原型）

> **状态：理论第一步已证/已数值核验，最小原型（MVP）在合成模块化因果世界中完成 3 种子对比实验。**
> 这不是“已经解决 JEPA”，也不是 AGI；这是一个可复现、可反驳、范围明确的研究起点。

有人放话“彻底解决 JEPA”。我们的回应不是对骂，而是把最基本的问题推清楚、写出代码、跑出对照实验：JEPA 为什么会坍塌？防坍塌到底保证了什么？什么情况下因子根本不可辨识？结构化先验到底能带来多少样本效率与适应优势？

## 收成一个东西：WARP

**WARP — Whitened Action-gated Residual Predictor**（白化动作门控残差预测器）。一句话核心：**LLM 预测下一个 token；WARP 预测下一个可控潜变化。**

```
ẑ_{t+1,i} = z_{t,i} + φ_i(z_{t,i}, a_t)
L = ||ẑ_{t+1} − sg(z̄_{t+1})||² + λ_w||Cov(z_t) − I||_F² + λ_s Σ_{i,j}||W^a_{i,j}||₂
```

一个 cell、一个公式、一个 loss：潜预测 + 白化防坍塌 + 动作列分组稀疏。最小可运行验证：`warp.py` + `test_warp.py`——2 个三元因子、2 个动作、16 条训练样本、留出 12 个未见组合，500 步后未见组合精确匹配 **100%**，潜有效秩 3.95/4，动作门控严格对角，4 个单元测试全部通过（CPU 约 1.5 秒）。短文与可直接发的推文串见 [`warp-article-zh.md`](warp-article-zh.md)。

## v0.3 新增：混合观测、消融、纯 JEPA（2026-12-18）

1. **因子对齐消融**：同架构下，动作稀疏项单独就能达到 N=32/64 全对（1.000），并把动作门控从 CE-only 的 0.376 提到 0.999；白化单独几乎没用（0.732 @ N=32），在这个有逐因子标签的玩具里 JEPA/白化不是取得满分的必要条件。
2. **未知混合观测**：`x = Q·one_hot(state)`，随机正交混合 `Q`，训练损失不看因子标签。新加双线性 WARP 单元 `z'_i = A_i z_i + Σ_j a_j B_ij z_i`（468 参数 vs 稠密残差 1,252、直接 MLP 1,308）：单混合矩阵下 N=64 三模型都能 1.000，但换 3 个混合矩阵后稀疏版平均只有 0.917（最低 0.773），**未分解完整双线性基线 1.000 全过**。结论：在混合观测上未证明稀疏 WARP 的样本效率优势，只有参数更少和动作图更可读。
3. **纯 JEPA 自监督（最小可用版）**：`Bilinear-WARP` + EMA target + 强防坍塌 `whiten=2.0` + action sparse，训练损失**不含观测重构、不含因子标签**，只预测下一潜状态。K=4 混合观测、留出 260 个组合、后验岭回归线性读出：N=64 0.946±0.093；N=128 0.973±0.034；**N=256 三个种子均 1.000**，潜有效秩 7.93/8。弱防坍塌（0.05）在 2/3 种子上会掉到 0.15–0.62，强防坍塌是关键。仍只是合成线性混合玩具，不是真实感知或“解决 JEPA”。

详情：[`results/v03_summary.md`](results/v03_summary.md)。新增测试 [`test_bilinear_warp.py`](test_bilinear_warp.py)，目前全部 10 个单元测试通过。

## v0.4 公开 JEPA 代码跟踪（2026-12-18 晚）

已查并阅读公开源码：`zju3dv/SADL`（378★，MIT）、`zju3dv/INTACT-JEPA`（1347★）、`lucas-maes/le-wm`（4719★）、`facebookresearch/vjepa2`（5026★），以及追踪仓库 `hhxpoint/solved-jepa`。SADL 源码核心是 **SIGReg 特征函数匹配 + 对被 BatchNorm projector 掩盖的上游编码器做单边 demand–supply canonical-capacity 约束**；INTACT 是 **局部意图 `z_{t+1}-z_t` 与目标意图 `sg(z_g)-z_t` 共用条件动作预测器**；LeWM 的 `jepa.py` 是像素 encoder→projector、action encoder、history predictor、CEM rollout。

实际移植并对照结果（[`results/v04_followup.md`](results/v04_followup.md)，原始 JSON 在 `results/jepa_sigreg_n64.json`、`jepa_reg_more_n64.json`、`jepa_action_n64.json`）：

- **SIGReg 移植**（`research/warp_regularizers.py`，独立重实现）：纯 JEPA、K=4 混合观测、N=64、3 种子，SIGReg 权重 0.1 时读出 0.715±0.147，0.5 时 0.601，2.0 时 0.395；与强 VICReg 同用也是 0.499。**负面**：不如强 VICReg(2.0)+sparse 的 0.946±0.093——把离散 one-hot 的线性混合硬拟合成连续高斯边际不适配。
- **INTACT 式本地动作似然辅助头**：N=64 读出均值 0.758–0.846（最好 0.846±0.092），也低于强 VICReg 纯 JEPA 的 0.946。**负面/未复现完整目标**。
- 保留的最佳纯 JEPA 配置不变：`Bilinear-WARP + EMA + latent prediction + VICReg whiten=2.0 + action group Lasso=2e-3`，N=256 三种子读出 1.000，有效秩 7.93/8。官方完整 SADL 架构（hidden H + BatchNorm projector Z）尚未在本机复现，不声称超过或复现 SADL 论文指标。

## v2.0 可安装统一多模态 JEPA 框架 `warpjepa`（2026-12-18）

仓库现在包含一个可安装、可训练、可断点续训、可评估、可推理的多模态包 `warpjepa/`：

- **统一架构**：`VisionEncoder`（CNN）、`TextEncoder`（Embedding + Transformer）、`AudioEncoder`（1D CNN）、`VideoEncoder`（逐帧 CNN + 时间池化）各自编码到同一维共享潜空间；每个模态在线编码后通过共享 predictor + 目标模态 query 预测其余模态的 EMA target 潜表示；VICReg 防坍塌；训练还加入对称 InfoNCE 跨模态对齐损失（`nce_weight` / `temperature`）。缺失模态时可只输入存在模态。
- **完整工程**：`pyproject.toml`、配置 `configs/omni_smoke.json`、数据 `warpjepa/data.py`（内置配对合成数据 + `load_torch_dataset` 接口）、训练/断点/评估/线性探针/跨模态检索、CLI `python -m warpjepa train|eval|predict`、示例权重 `checkpoints/omni_jepa_smoke.pt`、14 个单元测试全过（含模态 dropout、反向梯度、权重存取、1 轮训练冒烟）。
- **四模态实测（1024 条配对合成样本，100 轮，CPU 约 171 秒）**：总 loss 从早期约 3.0 降到 2.71，JEPA 0.065、VICReg 0.123、InfoNCE 2.59。冻结特征线性探针：**音频 100%、视频 80–85%，视觉/文本只有 0.05/0.13**；跨模态类级最近邻检索：**音频→视频 87%、视频→音频 94%**，但涉及视觉/文本的检索大多 0.00–0.25（随机类级约 10%）。结论：**音频↔视频已经对齐有效，视觉和文本在这个合成配对任务上仍没学会；整套包能训练、能保存、能被别人接着训练，但不是全模态已解决**。视觉上真正有效的仍是真实 MNIST JEPA（88.55% 线性探针）。

快速开始：

```bash
pip install -e .
python -m warpjepa train --config configs/omni_smoke.json
python -m warpjepa eval --config configs/omni_smoke.json
python -m warpjepa predict --config configs/omni_smoke.json
# 断点续训：python -m warpjepa train --config configs/omni_smoke.json --resume checkpoints/omni_jepa_smoke.pt
```

真实 MNIST 视觉 JEPA 仍是 `research/real_image_jepa.py`（88.55% 线性探针），尚未替换掉其视觉分支接入统一包。

## v1.0 真实图像 JEPA（2026-12-18 晚）

### 最新：CNN-JEPA 在真实 MNIST 达到 95.88% 线性探针

`research/real_image_jepa_cnn.py`：在线 CNN 编码器看被随机打码一个象限的真实图片，预测 EMA 目标编码器对完整图片的潜表征；VICReg 防坍塌；**训练无需标签、不做像素重构**。20,000 张无标签图、15 轮、CPU 约 260 秒、177,088 参数。

- 30 轮长训（观察过拟合后是否继续提升）：**96.28%** 测试准确率（10k 探针；权重 `results/real_mnist_cnn_jepa_30ep.pt`，结果 `results/real_mnist_cnn_jepa_30ep.json`），有效秩 66.32/128
- 15 轮、10,000 张探针训练集：**95.21%** 测试准确率
- 全部 60,000 张训练集特征训练线性探针：**95.88%**
- 同架构随机初始化编码器：91.29%
- 原始像素线性分类：89.92%
- 潜有效秩 53.78/128，特征标准差 1.048（未坍塌）
- 权重：`results/real_mnist_cnn_jepa.pt`；结果：`results/real_mnist_cnn_jepa.json`、`results/real_mnist_cnn_jepa_full_probe.json`；复评脚本：`research/eval_cnn_jepa_full_probe.py`。

边界：MNIST 手写数字、18 万参数小模型、笔记本 CPU 训练；监督 MNIST 上限约 99.8%，所以 95.88% 是真实自监督表征的进展，不是 SOTA，更不是解决 JEPA。

### Patch-Transformer JEPA 初版（历史记录）

不再用 one-hot 合成世界：`research/real_image_jepa.py` 在**真实 MNIST 手写数字图片**上端到端自监督训练。

- 每张 28×28 图切成 4 个 14×14 patch；随机遮住 1 个，在线编码器只看其余 3 个，预测器根据上下文预测**EMA 目标编码器**对被遮 patch 的潜表征；全图池化特征加 VICReg 防坍塌。**训练全程不用标签**，标签只在冻结后的线性探针评估时使用。
- 模型 113,600 个可训练参数，CPU 训练；保存了权重 `results/real_mnist_jepa_model.pt`。

真实结果（MNIST test 10,000 张，线性探针）：

| 设置 | 无标签训练量 | 线性探针准确率 |
|---|---:|---:|
| VICReg-JEPA（保存权重那次） | 20,000 张, 40 轮 | **88.23%** |
| VICReg-JEPA（更长） | 40,000 张, 50 轮 | **88.55%** |
| SIGReg-JEPA | 20,000 张, 40 轮 | 84.47% |
| 随机初始化同架构编码器 | — | 82.38% |
| 原始像素逻辑回归 | — | 89.92% |

**结论**：无标签 JEPA 学到了真实可迁移的视觉表征（比随机初始化同架构高 5.9–6.2 个百分点，潜有效秩 59.2/64 没塌）；但还差于直接拿原始像素做线性分类约 1.4 个百分点，更不是 SOTA 或“解决 JEPA”。SIGReg 在连续图像特征上能跑，但仍不如 VICReg 在这个小网络里。

## 核心结果一图流

**样本效率与组合泛化**（留出 260 个未见全局组合上的 4 因子全对率，3 种子均值；参数/步数匹配）：

| 训练样本 N | CAWM (6,099 参数) | Transformer WM (6,919 参数) | Dense MLP WM (6,028 参数) |
|---:|---:|---:|---:|
| 32 | **1.000 ± 0.000** | 0.201 ± 0.060 | 0.064 ± 0.016 |
| 64 | **1.000 ± 0.000** | 0.592 ± 0.237 | 0.162 ± 0.020 |
| 128 | **1.000 ± 0.000** | 0.932 ± 0.021 | 0.632 ± 0.084 |
| 256 | **1.000 ± 0.000** | 0.990 ± 0.009 | 0.999 ± 0.002 |

**持续适应**（改变 1 个因子的规则，用 32 条新样本微调 160 步；3 种子均值）：

| 模型 | 改动因子准确率 | 未改动因子联合精确率 | 4 因子全对率 |
|---|---:|---:|---:|
| CAWM | **0.987 ± 0.022** | **1.000 ± 0.000** | **0.987 ± 0.022** |
| Transformer WM | 0.851 ± 0.089 | 0.865 ± 0.087 | 0.747 ± 0.153 |
| Dense MLP WM | 0.456 ± 0.033 | 0.917 ± 0.026 | 0.422 ± 0.032 |

**内部诊断**：CAWM 潜表征有效秩均值 7.97（本质最大 8，无坍塌）；学到的动作→slot 门控几乎严格对角（对角均值 2.383 vs 非对角 <0.001）——稀疏因果边是从数据学出来的，不是写死的。

> 诚实的细节：更早的适应步数（~40 步）Transformer 适应更快但会遗忘其他因子；160 步时 CAWM 反超且零遗忘。实验是约 6k 参数的小模型、合成因子对齐向量观测，不能外推到像素级/前沿规模；详见技术报告“局限”一节。

## 理论与算法

- **P1（线性高斯定理，已证 + 数值核验）**：无约束线性 JEPA 的全局最优是 `E=0`（数值 loss `1.24e-36`）；加白化约束 `EΣxEᵀ=I_d` 后 `rank(E)=d`，最优预测器 `P*=EAΣxEᵀ`，剩余损失闭式
  `L(W)=tr(WΣ̃εWᵀ)+||WÃ(I−WᵀW)||_F²`。
  重要警告：`d=n` 时所有正交白化编码器损失相同（std `7.9e-17`）——防坍塌 ≠ 因子化。
- **P2（K=2 最小情形）**：动作→slot 分组稀疏 `Ω(θ)` 只在 `|b1|≠|b2|` 时钉住因子轴；`|b1|=|b2|` 时 `Ω(θ)≡2|b|`，**连续旋转不可辨识**——这是明确反例，迫使算法加入独立性/非高斯约束与多步非线性预测。
- **P3（玩具分离）**：K 个独立二元模块，模块化学习 `Θ(K)` 样本 vs 无结构查表 `Ω(2^K)`。
- **CAWM v0.2**：共享编码器 → K 个 slot；EMA 目标编码器；per-slot predictor 输入全部动作 + group Lasso 自动发现稀疏动作边；JEPA 潜损失 + VICReg 防坍塌 + 共享解码器监督下一状态。

## 目录（所有研究内容）

- [`warpjepa/`](warpjepa/) + [`pyproject.toml`](pyproject.toml) + [`configs/omni_smoke.json`](configs/omni_smoke.json) + [`test_omni.py`](test_omni.py)：统一多模态 JEPA 可安装包、配置与测试
- [`warp.py`](warp.py) + [`test_warp.py`](test_warp.py) + [`test_bilinear_warp.py`](test_bilinear_warp.py)：核心 WARP cell、双线性混合观测 cell 与单元测试（先跑这个）
- [`warp-article-zh.md`](warp-article-zh.md)：WARP 短文、标题与可直接发的 X 推文串
- [`technical-report.md`](technical-report.md)：完整技术报告（摘要、理论、算法、实验协议、结果、讨论与局限、下一步）
- [`x-thread-zh.md`](x-thread-zh.md)：可直接发的 X 推文串草稿（不点名、不带脏字、只摆可复现事实）
- `research/`
  - [`cawm-v0.1.md`](research/cawm-v0.1.md)：CAWM 算法提案
  - [`cawm-theory-step1.md`](research/cawm-theory-step1.md)：P1 严格推导、P2/P3 精确版本、数值验证记录
  - [`cawm-p2-minimal.md`](research/cawm-p2-minimal.md)：P2 最小 K=2 反例与修补条件
  - [`cawm_experiment.py`](research/cawm_experiment.py)：环境 + 三模型 + 样本效率/持续适应实验（约 150 秒 CPU 全量）
  - [`verify_p1.py`](research/verify_p1.py)、[`verify_p2.py`](research/verify_p2.py)：纯 numpy 数值核验
  - [`summarize_results.py`](research/summarize_results.py)：从原始 JSON 生成表格/CSV/SVG
  - [`warp_ablation.py`](research/warp_ablation.py)：同架构八种损失消融
  - [`warp_mixed_observation.py`](research/warp_mixed_observation.py)：混合观测、MLP/双线性 WARP、稠密基线、纯 JEPA 自监督
  - [`summarize_v03.py`](research/summarize_v03.py)：生成 v0.3 汇总
  - [`warp_regularizers.py`](research/warp_regularizers.py)：SIGReg / canonical capacity / SADL-style bridge 的独立重实现
  - [`summarize_followup.py`](research/summarize_followup.py)：生成公开代码跟踪报告
  - [`real_image_jepa.py`](research/real_image_jepa.py)：真实 MNIST 图像上的端到端自监督 JEPA（掩码 patch 预测 + EMA target + VICReg/SIGReg + 线性探针）
- `results/`
  - [`v04_followup.md`](results/v04_followup.md)：公开 SADL/INTACT/LeWM 源码要点与移植对照（含负面结果）
  - `real_mnist_jepa.json`、`real_mnist_jepa_run1.json`、`real_mnist_jepa_run2.json`、`real_mnist_jepa_sigreg.json`、`real_mnist_pilot.json`：真实图像实验原始记录
  - `real_mnist_jepa_model.pt`：20k/40 轮 VICReg-JEPA 保存的权重（online + target encoder）
  - [`v03_summary.md`](results/v03_summary.md)：v0.3 消融、混合观测、跨混合矩阵鲁棒性、纯 JEPA 结果
  - `ablation_v03.json`、`mixed_full_v03.json`、`jepa_pure_n64.json`、`jepa_pure_strong_n64.json`、`jepa_pure_max_n128_256.json` 等原始记录
  - [`results.json`](results/results.json)：全部原始运行记录（含每种子逐因子准确率、潜有效秩、动作门控）
  - [`summary.md`](results/summary.md)、[`sample_efficiency.csv`](results/sample_efficiency.csv)、[`adaptation.csv`](results/adaptation.csv)
  - [`sample_efficiency.svg`](results/sample_efficiency.svg)：样本效率曲线
- [`requirements.txt`](requirements.txt)、[`LICENSE`](LICENSE)

## 复现

```powershell
pip install -r requirements.txt
python research/verify_p1.py
python research/verify_p2.py
python research/cawm_experiment.py --mode full --threads 4
python research/summarize_results.py
# v0.3 单元测试
python -m unittest discover -s . -p "test_*.py" -v
# v0.3 消融 / 混合观测 / 纯 JEPA（CPU）
python research/warp_ablation.py --threads 4
python research/warp_mixed_observation.py --mode full --threads 4
python research/summarize_v03.py
# 真实 MNIST 图像 JEPA（会自动下载数据到 data/；CPU 约 90 秒 / 20k 图 40 轮）
python research/real_image_jepa.py --unlabeled 20000 --epochs 40 --threads 6
```

## 对“彻底解决 JEPA”的最低验证标准

1. 可复现的代码和权重/配置；
2. 论文或至少预印本，写清假设、基线和失败情形；
3. 与 JEPA/SADL/Transformer 世界模型在同等参数与算力下的对比。

在拿出这三样之前，“彻底解决”只是一个待验证声明，不是结果。本仓库同样不声称“解决 JEPA”，只给出可检验的第一步与公开的实验记录，欢迎复现、挑错或拿出真东西反驳。

---

**声明：本仓库全部文字、推导、代码与图表均由 AI 助手（DeepSeek Harness）生成；数值结果由脚本在本地实际运行产生并已核对。**
