<p align="center">
  <img src="assets/logo.png" width="140" alt="JEPA Engine logo"/>
</p>

# JEPA Engine（通用 JEPA 引擎）

基于联合嵌入预测架构（JEPA）的通用自监督表征学习引擎。当前处于研发测试阶段，已完成初步测试。

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-red.svg" alt="License MITNC-1.0"/></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-3776ab.svg" alt="Python 3.10+"/></a>
  <img src="https://img.shields.io/badge/tests-45%20passing-2ea043.svg" alt="Tests passing"/>
  <img src="https://img.shields.io/badge/status-R%26D%20testing-f59e0b.svg" alt="Status"/>
</p>

## 简介

JEPA Engine 以纯预测误差（MSE）和动量更新的目标编码器（EMA）为基础训练机制，在无对比学习、无方差正则项的条件下，从高噪声输入中提取稳定、边界清晰的模态结构，并在长时间训练中保持潜空间几何稳定。引擎包含残差自举训练算法、`U_dual` 双通路编码器、自校准参考模块，以及多模态训练框架 `warpjepa`。

## 核心模块

- **残差自举训练机制**：前置归一化残差编码器配合标准 `EMA=0.99` 目标编码器与纯 MSE 损失，在强背景干扰全程满功率下分离微弱模态。
- **`U_dual` 双通路编码器**：瞬时支路处理当前帧，历史支路处理过去 8 帧序列，在潜空间相加融合；一套固定超参数覆盖多个信号强度档位与随机世界。
- **自校准参考模块**：训练中后期引入冻结的内部参考编码器与正交普鲁克斯特斯（Procrustes）对齐约束，抑制长时程训练中的聚类边界松散与坐标系漂移。
- **多模态训练框架 `warpjepa`**：支持视觉、文本、音频、视频编码器组合与命令行训练评估，附带 CNN-JEPA 图像自监督基线。

## 快速开始

环境要求：Python ≥ 3.10，PyTorch ≥ 2.0（GPU 实验推荐 CUDA 版本）。

```bash
git clone https://github.com/jincheng3870682453-hash/warp.git
cd warp
python -m pip install -e .
```

运行 `U_dual` 最小示例（RTX 4060 上约 9～15 秒）：

```bash
PYTHONPATH=research python -c "from mode_gate_phase_transition import build_gate_world; from ultimate_res_jepa import UltimateResJEPA; w=build_gate_world('cuda', beta=0.05); m=UltimateResJEPA(w, 'demo', lags=(1,2,3,4,5,6,7,8), dz=64, hors=(4,), ema=0.99, lr=1.5e-3, wd=1e-4); print(m.run_job(4000, 0, milestones=(4000,))['final'])"
```

运行单元测试与框架冒烟测试：

```bash
python -m unittest discover -s . -p "test_*.py"
python -m warpjepa train --config configs/omni_smoke.json
```

## 初步测试结果

合成基准在背景干扰全程满功率、输入不删改、纯 MSE + `EMA=0.99` 条件下测试：

| 模态信号强度 beta | 训练步数 | 测试规模 | 平均线性探针准确率 linM | 平均聚类纯度 ARI |
|---|---:|---:|---:|---:|
| 0.10 | 4,000 | 3 个随机世界 × 4 种子 | 0.993 | 0.987 |
| 0.05 | 4,000 | 3 个随机世界 × 4 种子 | 0.975 | 0.903 |
| 0.03 | 8,000 | 3 个随机世界 × 4 种子 | 0.953 | 0.664 |
| 0.02 | 16,000 | 2 个随机世界 × 4 种子 | 0.922 | 0.751 |

- **10 万步自校准对照**：未启用自校准模块时，模态聚类纯度从 0.969 降至 0.206；启用自校准模块后保持在 0.901，线性探针准确率达 0.982。
- **图像基线**：CNN-JEPA 在 MNIST 上的冻结线性探测准确率为 95.88%（6 万样本拟合探针），30 轮基线达 96.28%。

## 文档与资料

- [详细测试数据、消融实验与全部结果图表](docs/benchmarks.md)
- [本地复现指南（环境变量、单包数据还原与逐条命令）](docs/reproduction.md)
- [纯 MSE 新机制探索实验记录（互相关算子、目标平滑与阴性结论）](docs/mechanism_exploration_2026_12_26.md)
- [局部动作因果接线与纯 MSE 自发模块分工实验记录（含一步闭式快修正与阴性结论）](docs/causal_modularity_2026_12_26.md)
- [经验定律、已验证特性与假设/待验证命题清单](docs/laws_and_hypotheses.md)
- [更新日志（CHANGELOG）](CHANGELOG.md)
- [早期理论与多模态研究报告](technical-report.md)
- [Release v0.5.0 完整原始数据包](https://github.com/jincheng3870682453-hash/warp/releases/tag/v0.5.0)
- [Gitee 国内镜像](https://gitee.com/jinchengjincheng/jepa-engine)

## 下一步研发计划

- 自校准参考模块的自动启停控制：根据内部簇紧致度指标自动确定参考快照的建立时机。
- 像素视觉扩展：将残差自举与自校准模块接入 CNN / ViT 骨干，在更大规模图像基准上开展测试。
- 将 `U_dual` 与自校准模块集成到 `warpjepa` 配置系统与命令行工具。

## 开源协议

本项目采用 **MITNC-1.0（MIT + NO CLAUDE License）** 许可协议：对除 Anthropic 及其关联方、Claude 系列与相关爬虫之外的任何用户，授权条款与 MIT 一致（可免费使用、修改、再分发和商用，需保留版权与协议声明）；禁止 Anthropic 及其关联方将本仓库内容用于任何用途，衍生作品须继续保留该限制条款。

协议全文见 [`LICENSE`](LICENSE)，协议来源：[the-shop/mitnc](https://github.com/the-shop/mitnc)。因包含特定主体排除条款，本协议属于源码可用（source-available）许可，GitHub 会将其显示为自定义协议（Other）。
