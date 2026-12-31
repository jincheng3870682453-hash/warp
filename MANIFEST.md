# WARP / WARPJEPA 全量清单

这个仓库不是只放权重，而是把目前所有能公开的东西都放进来了：理论推导、失败实验、合成数据实验、真实 MNIST 图像实验、四模态统一训练包、全部原始结果 JSON、模型权重、测试、训练/评估/推理脚本、宣传文案和校验和。

## 1. 可安装多模态框架 `warpjepa/`

- `warpjepa/model.py`：VisionEncoder、TextEncoder、AudioEncoder、VideoEncoder、共享 predictor、EMA target。
- `warpjepa/data.py`：配对合成多模态数据集 + 外部 `.pt` 数据加载接口（v0.5 修复类别原型跨 split 不共享 bug，`prototype_shared=True` 默认开启）。
- `warpjepa/train.py`：训练、断点保存/恢复、线性探针、跨模态检索评估（v0.5 新增 `soft_target` InfoNCE 与 `retrieval_target`/`retrieval_raw` 指标）。
- `warpjepa/__main__.py`：`train | eval | predict` CLI。
- `pyproject.toml`：可 `pip install -e .`；命令 `warpjepa`。
- `configs/omni_smoke.json`：四模态 100 轮训练配置。
- `checkpoints/omni_jepa_smoke.pt`：旧版四模态权重（保留作历史记录，训练于修复前数据划分）。
- `checkpoints/omni_jepa_smoke_fixed.pt`：v0.5 修复原型共享后 100 轮训练的四模态权重（评估见 `results/omni_smoke_fixed.json`）。
- 测试：`tests/test_omni.py`、`tests/test_jepa_fixes.py`（v0.5 新增 8 个回归测试）。

## 2. 真实图像 JEPA（真实 MNIST）

- `research/vision/real_image_jepa.py`：patch 版自监督 JEPA。
- `research/vision/real_image_jepa_cnn.py`：CNN 版自监督 JEPA（当前最强：30 轮线性探针 96.28%，10k probe split；15 轮 95.21%；权重均在 `results/`）。
- `research/vision/eval_cnn_jepa_full_probe.py`：用完整 60k 特征重训线性探针的复评脚本。
- 权重：
  - `results/real_mnist_cnn_jepa_30ep.pt`（30 轮，最新）
  - `results/real_mnist_cnn_jepa.pt`（15 轮）
  - `results/real_mnist_cnn_pilot.pt`（5 轮小试）
  - `results/real_mnist_jepa_model.pt`（patch 版）
- 原始结果：`results/real_mnist*.json`（忠实保留所有正负结果）。

## 3. 理论与 toy 实验

- `warp.py`：原始 WARP cell、BilinearActionCell、VICReg。
- `docs/cawm/cawm-v0.1.md`、`cawm-theory-step1.md`、`cawm-p2-minimal.md`：提案、P1 线性高斯定理推导与数值核验、P2 反例。
- `research/cawm/verify_p1.py`、`verify_p2.py`：纯 numpy 数值核验。
- `research/cawm/experiment.py`、`warp_ablation.py`、`warp_mixed_observation.py`、`warp_regularizers.py`：对齐/混合观测消融、纯 JEPA、SIGReg、INTACT 风格动作头等。
- `research/*summarize*.py`：所有表格/CSV 汇总脚本。
- `results/`：全部原始 JSON/CSV/SVG/Markdown 实验记录，包括负面结果。

## 4. 测试（当前全部通过）

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

- `tests/test_warp.py`：WARP 原始单元测试
- `tests/test_bilinear_warp.py`：双线性混合观测 cell
- `tests/test_regularizers.py`：SIGReg / canonical capacity / SADL bridge
- `tests/test_omni.py`：统一多模态包前向、反向、模态 dropout、checkpoint、训练冒烟
- `tests/test_collapse_geometry.py`、`tests/test_jepa_fixes.py`、`tests/test_jepa_phase_physics.py` 等：当前合计 **81 个单元测试全部通过**

## 5. 文档与宣传

- [英文首页](README.md) · [中文首页](README.zh-CN.md)：三帧运动挑战、模型成绩和复算命令
- `docs/technical-report.md`：完整技术报告
- 首帖配[三帧题图](assets/social-preview.png)，揭晓答案时配[后八帧动图](assets/turnback.gif)。[图片生成脚本](scripts/generate_logo.py)
- `results/v03_summary.md`、`results/v04_followup.md`：阶段汇总
- `research/vision/omni_alignment_audit.py`（结果 `results/omni_alignment_audit.json`）、`research/cawm/pure_jepa_bias_audit.py`（结果 `results/pure_jepa_bias_audit.json`）：v0.5 多模态对齐根因审计与纯 JEPA 坍塌/泛化解耦 + JEPA-loss 开关消融（252 次运行）
- `docs/technical-report.md` 第 11 节：v0.5 完整审计报告（含与 2026-12-23~25 社区最新动态的关联）
- `LICENSE`（MITNC-1.0）、`requirements.txt`、`SHA256SUMS`（本清单全部文件校验和）

## 6. 数据说明

MNIST 原始数据不重复提交到 git（公开数据集，脚本 `torchvision.datasets.MNIST` 自动下载到 `data/`）；统一多模态包内置生成器可直接复现实验。所有第三方参考仓库（SADL/INTACT/LeWM/V-JEPA2）只作为公开来源调研，未把其源码打包进本仓库；我们自己的独立重实现放在 `warpjepa/` 与 `research/cawm/warp_regularizers.py`，原仓库地址与许可证在其 README 中注明。

## v0.6 防坍塌正则几何与闭环规划审计（2026-12-25 第二轮增补）
- `warp.py`：新增 `predictive_infonce(pred, target, tau=0.1, soft=True, kernel_tau=0.05)` 无逐维方差下限的对比式防坍塌正则（软目标核 / 硬实例两种模式）。
- `research/physics/jepa_collapse_geometry_audit.py`：冗余潜维度（16 维 vs 内禀 8 维）+ 不可预测背景噪声观测下的闭环潜空间 MPC 规划基准；对比 VICReg / SIGReg / 硬 InfoNCE / 软目标对比 / 纯对比无 MSE / 多种权重敏感性 / JEPA-off（1 步与 3 步下一观测预测）对照。
- `results/jepa_collapse_geometry_audit.json`：全部逐 run 原始结果与汇总。
- `tests/test_collapse_geometry.py`：新增 5 个单元测试（总单测 27 个）。

## v0.7 JEPA 潜空间相变物理、拓扑量子化与群表示自组织（2026-12-25 第三轮增补）
- `research/physics/jepa_phase_physics.py`：自包含相物理实验模块与统一 CLI（`forces` / `random_base` / `scan` / `crystal` / `rescue` / `hysteresis` / `gauss` / `nucleation` / `mlp` / `blind` / `sustain` / `all`），直接复用 `jepa_collapse_geometry_audit.py` 的世界与模型基元；内置修正版 `crystal_metrics`（修正组间平方和计数因子与组内平方和直接求和）、`topo_lindemann`（无标签 Betti-0 主平台与拓扑 Lindemann 比）、`group_representation_metrics`（子空间正交性、等边三角形几何、转移谱单位根误差、奇异值比）、`MLPJEPA` 非线性编码器对照与 checkpoint 自动补齐。
- `research/physics/summarize_phase_physics.py`：从原始 JSON 自动计算全部统计量、配对 Wilcoxon / t 检验、Fisher 精确检验与随机策略基线，输出 `results/jepa_phase_summary.json`。
- `research/physics/plot_jepa_phases.py`：生成 5 张多面板图到 `results/phase_figures/`。
- `results/jepa_phase_*.json` 原始结果（共 13 份）：
  - `jepa_phase_forces.json`（4 类正则精确方向导数 F(δ) 曲线与 α）、`jepa_phase_random_baseline.json`（未训练随机编码器基线，3 seeds）
  - `jepa_phase_scan_lambda.json`（105 次 λ 扫描）、`jepa_phase_crystal.json`（54 个干净重算模型，含 km_ari、拓扑与群表示指标，修正了早期临时脚本的 r2_state/sep_ratio 计算错误）
  - `jepa_phase_rescue.json`（98 组死锁救援对照）、`jepa_phase_hysteresis.json`（20 条升降支回线，dwell 200/800）、`jepa_phase_gauss_world.json`（45 组连续高斯 AR(1) 世界先验匹配对照）
  - `jepa_phase_nucleation.json`（48 组临界晶种曲线）、`jepa_phase_persistence.json`（18 条长期驻留/自遗忘轨迹）、`jepa_phase_mlp_group.json`（9 组非线性 MLP 群表示检验）
  - `jepa_phase_blind_val.json`（24 组全新混合矩阵 Q=992/993 与全新种子 5–7 盲测预热退火）、`jepa_phase_sustain.json`（51 组晶格预结晶后的低场/零场自维持测试）
  - `jepa_phase_summary.json`：汇总统计（报告与 README 所有数字的单一来源）
- `results/phase_ckpts/`：54 个 C1 预训练 checkpoint（每个约 16 KB，供 rescue/nucleation/sustain/可视化直接加载复现）。
- `results/phase_figures/`：5 张 PNG 多面板图（恢复力与相图、四相子空间投影与 Betti-0 平台、群表示与 3^m 量子化、成核/磁滞/自维持、盲测与高斯世界对照）。
- `tests/test_jepa_phase_physics.py`：新增 11 个单元测试（总单测 38 个），覆盖恢复力指数、坍塌点梯度消失、拓扑平台恢复、指标修正边界与精确 C₃ 等边三角形/单位根群表示检验。
- `.gitignore`：忽略 `__pycache__/` 等缓存文件。
- `docs/technical-report.md` 第 13 节：完整定理证明、相分类、机制解释、文献对照与负面结果/边界声明。
