# 纯 MSE JEPA 新机制探索实验记录（2026-12-26）

本轮探索目标：在纯 MSE 预测损失与 EMA 目标编码器（不加对比损失、不加方差或分布正则、训练不使用标签、背景干扰从头满功率输入）的前提下，寻找新的内部运算机制，突破普通 MLP 的干扰锁死与第 2 相（线性可读但不成簇）瓶颈。

所有实验数据（约 1100 组 GPU 运行记录）以 JSON 原文件保存在 `results/first_principles/`，脚本位于 `research/`。本轮结果为研发过程中的机制筛选记录，结论范围以所测世界与超参为准。

## 1. 实验台与测试世界

- 原加性干扰世界：`research/dynamics/mode_gate_phase_transition.py` 的 `build_gate_world`（8 个离散隐藏模态，信号幅度 `beta` 直接叠加）。
- 载波调制世界 v2：`research/search/mech_world_v2.py` 的 `build_am_world`。隐藏模态向量乘以带相位随机游走的余弦载波 `cos(phi_t)` 后混入 6 路强正弦背景、尖刺噪声并经正交矩阵混合。
  - 校准事实：在 `beta <= 1.5` 区间，带标签监督 MLP 也出现过拟合（训练准确率 0.95、留出测试约 0.14），信号在物理上难以泛化解码；在 `beta=4.0` 区间，监督 MLP 留出测试约 0.93，而原始输入线性探针约 0.17～0.20，属于“线性难读、非线性能解码”的有效区间。
- 实验脚本：
  - `research/search/novel_mech_lab.py`：单帧/多滞后拼接 MLP 实验台（CUDA Graph 加速），运行 `run_jobs(jobs, out_path, tag)`。
  - `research/search/mech_lab2.py`：多算子编码器对比台 `Lab2Runner`（窗口输入 W=8/16/24）。
  - `research/search/svq_lab.py`：梯度塑形离散码本 `SVQRunner`。
  - `research/search/anneal_lab.py`：内部权重与 EMA 节拍退火扰动 `AnnealRunner`。

## 2. 观察到正效果的算子与现象

1. **目标时间低通滤波算子（`temporal_target`）**：预测目标取目标编码器在未来时刻附近过去 `tw` 帧潜向量的指数加权平均，替代单帧瞬时目标。
   - 在原世界 `beta=0.05`、单帧普通 MLP（无残差无 LayerNorm）上，`tw=8, rho_t=0.85` 使 4000 步 KMeans ARI 达到约 0.90（基线约 0.0～0.21），10000 步 KMeans ARI 0.909、高斯混合 ARI 0.907、5 近邻纯度 0.955。
   - 跨世界解锁：世界种子 `777`、`beta=0.05`、8000 步下，普通 MLP 基线 `linM≈0.086`，目标平滑后 `linM≈0.93, ARI≈0.83`；`beta=0.03` 单帧下基线 4 种子 `ARI≈0.003`，`tw=8, rho_t=0.85` 实现 4/4 解锁（均值 `linM≈0.827, ARI≈0.555`）。
   - 在 `beta=0.02`、4 帧输入普通 MLP 上，`hor=6, tw=8, rho_t=0.88` 跨两个随机世界 8 次测试 `linM` 均不低于 0.873。
   - 边界：平滑窗口覆盖当前时刻邻域（含目标侧时间去噪成分）；窗口严格放到纯未来（最小偏移 >= t+3）时单帧 `beta=0.02` 22 组全部回到约 0.12。该算子加速成核结晶，但 10 万步无自校准条件下仍出现长期漂移（ARI 从 0.94 滑至 0.5～0.76）。
   - 数据来源：`nm_wave1_weak.json`、`nm_tt_lags4_b02.json`、`nm_wave3_futurewin.json`、`nm_tt_100k_b05.json`。

2. **跨时间互相关算子（`corr2` / `Corr2Enc`）**：内部两路独立线性投影 `u, v`（维度 `dc=24`），对多个时间延迟 `lag` 计算 `mean_t(u_t ⊗ v_{t+lag})` 外积张量拼接，经 LayerNorm + 单层 Linear 映射到潜空间。
   - 在原世界 `beta=0.02`、窗口 W=16 下，`linM` 稳定达到 0.90～0.95（并联线性支路变体 `corr2_hyb` 最高 0.956），同窗口普通 MLP 约 0.12～0.14。
   - 在载波调制世界 `beta=4.0～5.5` 下，`linM` 最高 0.80～0.84，5 近邻同类比例 0.562；同条件下残差 MLP 约 0.11、普通 MLP 约 0.20、因果 1D 卷积约 0.11。
   - 预测未来原始观测的能力：用当前潜向量经岭回归预测未来第 4 帧原始观测，`corr2` 在测试段 R² 为 0.32（同条件下普通 MLP 为 -0.26）。
   - 边界：`corr2` 的 KMeans ARI 仅 0.03～0.21（有效秩约 35～50），处于线性可读但簇不紧凑的第 2 相；载波世界中 6 万步长跑 `linM` 从约 0.80 下滑至约 0.39。在其输出上叠加残差或 GLU 非线性主干反而降低 `linM`。
   - 数据来源：`lab2_wave2.json`、`lab2_wave4_corr2.json`、`lab2_wave7_crossworld.json`、`lab2_wave11_hyb.json`。

3. **信号嵌入方式与通路结构的匹配现象**：在原加性世界有效的残差直连（`res_mlp`）在载波调制世界失效（`linM≈0.11`）；在载波世界有效的互相关与乘法门控算子（`corr2`、`glu`、`quad_energy`）在原加性世界簇纯度偏低。加法直通通路对加性嵌入信号有效，二阶互乘通路对乘性调制信号有效。

4. **温和权重退火对临界可结晶架构的作用**：普通 MLP 配目标平滑（`tw=8, rho_t=0.85, lr=6e-4`）在原世界 `beta=0.02`、24000 步下，无扰动对照 4 种子平均 ARI 为 0.737（最低 0.563）；叠加学生编码器权重退火高斯噪声（每步标准差为层权重标准差的 `sigma` 倍，从 1000 步到 18000 步线性降至 0）在 `sigma=0.005` 时平均 ARI 提升到 0.812（最低 0.717）。更高噪声强度（0.015）无进一步增益。
   - 数据来源：`anneal_w3_mlp_crit.json`。

## 3. 主要阴性结论（已止损方向）

1. **第 2 相的状态稳定性**：以 `corr2` 稳定形成的高 `linM`（0.85～0.95）、低 ARI（0.01～0.08）状态为起点，施加慢老师权重噪声脉冲、EMA 节拍短促或持续下调（0.8～0.9）、EMA 循环调度、学生权重退火噪声（每步至 0.02 权重标准差并线性冷却至 0）、纯线性预测头、weight decay 0～0.05、随机多视野采样（hor 2～48）、互相关后叠残差/GLU 主干，均未使 KMeans ARI 突破约 0.2。冷却撤去扰动后模型回到 `linM≈0.9, ARI≈0.02` 状态（`anneal_w1a.json`、`anneal_w2b.json`、`lab2_wave10_lpred_wd.json`）。
2. **离散码本在纯 MSE 下的塌缩**：在无多样性或承诺正则损失时，无论采用 EMA 均值更新码本还是直通梯度训练码本，离散向量量化瓶颈均无法自发对齐隐藏模态——EMA 码本去切分背景（`codeARI≈0.04`），梯度直通码本全部塌缩到单一码本（`used=1, maxS=1.0`）（`lab2_wave5_vq.json`、`svq_wave1.json`）。
3. **其他证伪算子**：原型未来字典（自强化全塌缩，有效秩 1）、记忆库检索目标（单帧锁死）、跨时间尺度一致性门控（偏弱）、k-WTA 稀疏通道配额（阻断早期协调导致全部锁死 0.12）、分组独立预测头（锁死 0.12）、时间迟滞路由（`linM≈0.92` 但 KMeans ARI 与路由对齐 ARI 均为 0）、朴素历史状态累加（锁死 0.13）、Muon 权重正交更新与 QR 正交层（提升有效秩到 40～63，停在 `linM≈0.9, ARI≈0` 的第 2 相）。

## 4. 快速复现入口

```bash
# 原世界目标平滑对照（单组 8000 步在 RTX 4060 上约 3～5 秒）
PYTHONPATH=research python -c "from novel_mech_lab import run_jobs; run_jobs([dict(mech='baseline', beta=0.05, T=8000, seed=0, lags=(1,)), dict(mech='temporal_target', beta=0.05, T=8000, seed=0, lags=(1,), mkw={'tw':8,'rho_t':0.85})], out_path='results/repro/tt_check.json', tag='repro')"

# 载波调制世界互相关算子与普通 MLP 对照
PYTHONPATH=research python -c "from mech_lab2 import run_jobs; run_jobs([dict(kind='mlp', beta=4.0, T=8000, seed=0, W=8, hor=4, mkw={}), dict(kind='corr2', beta=4.0, T=8000, seed=0, W=8, hor=4, mkw={'dc':24,'lags':list(range(-4,5)),'tw':6,'rho_t':0.8})], out_path='results/repro/corr2_check.json', tag='repro')"
```
