# 本地复现指南（原始数据、环境变量与逐条命令）

本文档说明如何在本地还原 JEPA Engine 的全部原始仿真世界数据，并用报告中的固定超参数重跑出 [`benchmarks.md`](benchmarks.md) 中的测试结果。项目概览见 [`README.md`](../README.md)。

## 1. 硬件与软件环境

- **参考测试硬件**：Windows 11，NVIDIA RTX 4060 8GB（PyTorch CUDA 版，cu124）。文中耗时均指 RTX 4060 单卡独占运行时的实测耗时。
- **软件要求**：Python ≥ 3.10、PyTorch ≥ 2.0、`numpy`、`scikit-learn`、`matplotlib`、`pillow`；运行 MNIST 图像基线另需 `torchvision`。
- **本项目原开发环境**：Python 解释器位于 `G:/JPEA/.venv/Scripts/python.exe`，项目根目录为 `G:/JPEA`。外部用户将下面命令中的 `python` 换成自己环境中的 Python 解释器即可。

### 安装

```bash
git clone https://github.com/jincheng3870682453-hash/warp.git
cd warp
python -m pip install -e .
# 需要跑 MNIST 图像基线时：
python -m pip install -e ".[data]"
```

若默认 PyPI 下载超时，可改用国内镜像（本机实测清华镜像可正常安装）：

```bash
python -m pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 2. 环境变量说明

以下环境变量用于控制缓存、临时文件和输出目录的位置：

| 环境变量 | 默认值 | 作用 |
|---|---|---|
| `JEPA_CACHE_DIR` | `<仓库根目录>/.cache` | 仿真世界 `.pt` 缓存文件的读写目录 |
| `JEPA_RESULTS_DIR` | `<仓库根目录>/results/first_principles` | 消融、自校准、冲击、窗口扫描等脚本的输出 JSON 目录 |
| `ULT_OUT` | `<仓库根目录>/results/first_principles/ultimate_res_jepa_results.json` | `ultimate_res_jepa.py` 的输出 JSON 完整路径 |
| `TMP` / `TEMP` / `TMPDIR` | 系统临时目录 | 系统与 pip 临时文件目录（本机开发时指向 `G:/JPEA/.cache/tmp`，确保临时文件不落在 C 盘） |
| `PYTHONPATH` | 无 | 运行 `research/` 下单个脚本时已自动按脚本位置加入路径；运行 `python -c` 片段时需设为 `research` |

**断点续跑规则（重要）**：训练脚本默认读取输出 JSON 中已有的记录并跳过相同参数组合的实验。仓库内已附带报告使用的原始结果 JSON。若要完整重新训练并与报告数字逐项比对，请按下文命令把输出路径指向全新的 `results/repro/` 目录，原有报告数据保持不变。

设置环境变量的写法：

- **Git Bash / Linux / macOS**：`export JEPA_CACHE_DIR="$PWD/.cache"`、`export PYTHONPATH=research`
- **Windows PowerShell**：`$env:JEPA_CACHE_DIR = "$PWD\.cache"`、`$env:PYTHONPATH = "research"`
- **Windows CMD**：`set JEPA_CACHE_DIR=%CD%\.cache`

## 3. 获取原始仿真世界数据（两种方式）

仿真世界生成器为 `research/mode_gate_phase_transition.py` 中的 `build_gate_world(device, beta, stay_prob, seed, n_frames=80000)`。文件名格式为 `gate_world_b{beta}_p{stay_prob}_s{seed}.pt`，内部包含 8 个张量字段：`base_x`（含满功率背景干扰的观测）、`base_x_nodecoy`（无背景干扰观测）、`eps`、`spikes`、`M`（隐藏模态标签，仅评估用）、`D`（干扰潜变量）、`X`、`V`。

### 方式 A：使用 Release 单包内的原始 `.pt` 文件（推荐，逐字节与报告一致）

GitHub Release `v0.5.0` 提供单个完整数据包附件：

- 附件地址：<https://github.com/jincheng3870682453-hash/warp/releases/tag/v0.5.0>
- 数据包文件名：`jepa-engine-full-v0.5.0.tar.gz`（单个压缩包，体积约 1.8 GB，低于 GitHub 单附件 2 GiB 上限）
- 校验文件：`SHA256SUMS.txt`

解压与校验（Windows 10+ 自带 `tar` 命令，Git Bash 亦可执行）：

```bash
sha256sum -c SHA256SUMS.txt
# Windows CMD 可用：certutil -hashfile jepa-engine-full-v0.5.0.tar.gz SHA256
tar -xzf jepa-engine-full-v0.5.0.tar.gz
cd jepa-engine-v0.5.0
mkdir -p .cache
cp cache_worlds/*.pt .cache/
```

单包内部结构（顶层目录 `jepa-engine-v0.5.0/`）：

| 路径 | 内容 |
|---|---|
| `cache_worlds/` | 15 个核心原始世界 `.pt` 原文件（覆盖下述全部 `U_dual` 测试、消融、自校准、冲击和主窗口网格） |
| `results/` | 全部原始实验结果 JSON、CSV、结果 PNG/SVG 图、MNIST 训练产物与模型权重 |
| `research/`、`warpjepa/`、`scripts/`、`configs/` | 全部训练代码、评估脚本与多模态框架源码 |
| `README.md`、`CHANGELOG.md`、`LICENSE`、`technical-report.md`、`docs/`、`assets/` | 文档、图表资源与 MITNC-1.0 协议全文 |
| `repo-history.bundle` | 完整 git 提交历史包（含 `main` 分支与 `v0.5.0` 标签） |

`cache_worlds/` 直接放入的 15 个世界覆盖关系：

- 世界 `seed=4242`：`beta` 为 `0.015 / 0.02 / 0.025 / 0.03 / 0.035 / 0.05 / 0.07 / 0.1`（8 个）。
- 世界 `seed=777`：`beta` 为 `0.02 / 0.03 / 0.05 / 0.1`（4 个）。
- 世界 `seed=888`：`beta` 为 `0.03 / 0.05 / 0.1`（3 个）。

因此下文 `U_dual` 主表（`grid_a`）、10 万步自校准（`drift_a`）、残差消融、自校准对照、干扰冲击测试、主窗口网格与 `beta=0.025` 留出验证在解包后**无需重建即可直接运行**，输入张量与报告实验逐字节一致。

如需从 `repo-history.bundle` 还原独立 git 仓库（含完整提交历史）：`git clone repo-history.bundle warp-history`。

### 方式 B：用确定性脚本重建其余世界缓存

包内未直接放入的其余早期扫描世界缓存（例如 `beta=0.004/0.008/0.012`、驻留概率扫描 `stay_prob` 系列等）可按清单精确重建：

```bash
python research/rebuild_world_cache.py --workers 6
```

- 清单文件：`results/first_principles/world_cache_manifest.json`，列出全部 **32 个** `.pt` 世界文件（31 个门控世界 + 1 个动作摆锤世界）的生成参数、文件 SHA256 和张量内容哈希 `tensor_sha256`。
- 每个世界在独立子进程中重建后，脚本先对 7 个核心张量（`base_x, eps, spikes, M, D, X, V`）计算 `tensor_sha256` 并核对一致，再移入目标 `.cache` 目录。
- 全部 32 个世界的 `tensor_sha256` 均已在原缓存上离线验证匹配（32/32），张量内容完全一致（重建文件的 zip 容器元数据可能不同，故文件字节 SHA256 仅作原始文件参考，内容一致性以 `tensor_sha256` 为准）。
- 默认只补齐缺失文件，不覆盖已有缓存。单世界模拟（80,000 帧 RK4 积分）在 CPU 上约需 30～35 秒，6 并发补齐全部缺失世界约 3～5 分钟。可用 `--files gate_world_b0.1_pNone_s777.pt` 指定单个文件，或 `--out-dir` 指定输出目录。
- 训练时若缓存目录缺少某个世界，`build_gate_world` 也会自动运行模拟并保存该文件（首次调用与 `_BASE_TRAJ_CACHE` 批量内调用采用两套确定性的投影随机流分支，重建脚本已按清单记录逐文件对应分支并做张量级核验）。

## 4. 评价指标统一口径

`ultimate_res_jepa.py` 与相关评估代码使用统一的评估协议：

- **样本区间**：`pos = torch.linspace(55000, 62000, 2048).long()`，共 2048 帧，潜空间特征 `Z` 先减去均值。
- **`linM`（`lin_M`）**：前 1024 样本用岭回归拟合 8 维 one-hot 标签（正则 `reg=5.0`，偏置项不正则化），在后 1024 样本上取 `argmax` 计算准确率，随机基线为 `1/8 = 0.125`。
- **`ARI`（`km_ari`）**：`KMeans(n_clusters=8, n_init=4, random_state=0)` 聚类结果与真实模态标签的调整兰德指数（`sklearn.metrics.adjusted_rand_score`）。
- **`R²_D`（`R2_D`）**：潜空间特征线性还原背景干扰潜变量 `D` 的决定系数（按目标维度方差归一），用于确认模型在学习隐藏模态的同时保留了背景信号信息。

## 5. 逐条复现命令与预期结果

以下命令默认在仓库根目录（直接 clone 的仓库，或解包后的 `jepa-engine-v0.5.0/` 目录并已完成第 3 节的 `.cache` 拷贝）下执行。

### 5.1 单元测试与框架冒烟测试

```bash
python -m unittest discover -s . -p "test_*.py"
python -m warpjepa train --config configs/omni_smoke.json
```

预期：45 个单元测试全部 `OK`（本机约 23 秒）；`omni_smoke.json` 正常生成 `results/omni_smoke.json` 并输出训练评估摘要。

### 5.2 `U_dual` 最小冒烟测试（十几秒验证自举）

Linux / macOS / Git Bash：

```bash
PYTHONPATH=research python -c "from mode_gate_phase_transition import build_gate_world; from ultimate_res_jepa import UltimateResJEPA; w=build_gate_world('cuda', beta=0.05); m=UltimateResJEPA(w, 'demo', lags=(1,2,3,4,5,6,7,8), dz=64, hors=(4,), ema=0.99, lr=1.5e-3, wd=1e-4); print(m.run_job(4000, 0, milestones=(4000,))['final'])"
```

PowerShell：

```powershell
$env:PYTHONPATH = "research"; python -c "from mode_gate_phase_transition import build_gate_world; from ultimate_res_jepa import UltimateResJEPA; w=build_gate_world('cuda', beta=0.05); m=UltimateResJEPA(w, 'demo', lags=(1,2,3,4,5,6,7,8), dz=64, hors=(4,), ema=0.99, lr=1.5e-3, wd=1e-4); print(m.run_job(4000, 0, milestones=(4000,))['final'])"
```

预期：单组 4000 步训练实测约 **9～15 秒**（不含首次世界构建），`lin_M` 约 `0.95～0.99`，`km_ari` 约 `0.85～0.99`。

### 5.3 `U_dual` 跨世界主表（对应 benchmarks 第 3.2 节与 README 测试表）

新增 `grid_a` 子命令专门运行 `U_dual` 单候选（36 组主表 + 8 组 `beta=0.02` 共 44 次独立训练）：

```bash
mkdir -p results/repro
ULT_OUT="results/repro/ultimate_grid.json" python research/ultimate_res_jepa.py grid_a
```

PowerShell 写法：

```powershell
$env:ULT_OUT = "results/repro/ultimate_grid.json"; python research/ultimate_res_jepa.py grid_a; Remove-Item Env:ULT_OUT
```

- **预计耗时**：44 组训练总训练时长实测约 **11.7 分钟**（单组平均 16 秒，区间 9～37 秒）。
- **原始报告文件**：`results/first_principles/ultimate_grid.json`（含 44 行记录）。
- **预期数值**：复现结果与下表存在个位数种子的正常 GPU 浮点波动范围内，均值接近下表：

| beta | T | 世界数 × 种子数 | 平均 linM | 平均 ARI |
|---|---:|---:|---:|---:|
| 0.10 | 4,000 | 3 × 4 = 12 | 0.993（最低 0.989） | 0.987（最低 0.977） |
| 0.05 | 4,000 | 3 × 4 = 12 | 0.975（最低 0.945） | 0.903（最低 0.745） |
| 0.03 | 8,000 | 3 × 4 = 12 | 0.953（最低 0.912） | 0.664（最低 0.389） |
| 0.02 | 16,000 | 2 × 4 = 8（世界 4242、777） | 0.922（最低 0.898） | 0.751（最低 0.714） |

### 5.4 10 万步自校准对照（对应 benchmarks 第 4.2 节）

```bash
ULT_OUT="results/repro/ultimate_drift_a.json" python research/ultimate_res_jepa.py drift_a
```

- **预计耗时**：共 8 次 100,000 步训练（4 个无自校准 `U_dual_noanc` + 4 个自校准 `U_dual_sc8k`），实测总训练时长约 **15.2 分钟**（单次平均 114 秒，区间 67～228 秒；无锚组约 67～80 秒/次，自校准组因定期 SVD 对齐耗时更长）。
- **原始报告文件**：`ultimate_drift_a.json` 与 `ultimate_drift_noanc_metrics.json`。
- **预期结果**：第 4,000 步两组 `ARI` 均约 `0.969`；至第 100,000 步，无自校准组 `linM≈0.948`、`ARI` 均值约 `0.21`（种子间区间约 `0.02～0.38`），自校准组 `linM≈0.982`、`ARI≈0.90`。

### 5.5 残差与 LayerNorm 消融（对应 benchmarks 第 2 节）

```bash
JEPA_RESULTS_DIR="results/repro" python research/ablate_res_ln.py
```

- **任务规模**：6 种编码器变体 × 潜空间维度 `{32, 64}` × `beta` `{0.05, 0.1}` × 4 种子 = 96 次 4,000 步训练。
- **预计耗时**：约 **15～25 分钟**（按单组 10～16 秒估算）。
- **预期结果**：`res_LN_pre`（dz=64）在 `beta=0.05 / 0.1` 上分别约 `0.95 / 0.90`、`0.99 / 0.99`；`res_only_noLN`（dz=64）约 `0.91 / 0.78`、`0.99 / 0.95`；无残差的 `LN_only_*` 与 `plainMLP_outLN` 全部维持在 `linM≈0.11～0.13`、`ARI≈0.00`。

### 5.6 单支路 6 万步自校准方案对照（对应 benchmarks 第 4.3 节）

```bash
JEPA_RESULTS_DIR="results/repro" python research/ad_self_correct.py --jobs "base:0.05:60000:0,1,2;anc_procrustes[lambda_anc=0.05]:0.05:60000:0,1,2;anc_direct[lambda_anc=0.03]:0.05:60000:0,1,2;fb_lam[signal=rel_dev,d_target=0.35,kp=0.05,ki=0.1,lam_min=0,lam_max=0.08]:0.05:60000:0,1"
```

- **任务规模**：4 种方案共 11 次 60,000 步训练。
- **预期均值**：无自校准 `linM=0.938 / ARI=0.597`；Procrustes（λ=0.05）`0.953 / 0.881`；直接参考模块（λ=0.03）`0.955 / 0.859`；闭环 PI 控制 `0.954 / 0.877`（2 种子）。
- **输出文件**：`<JEPA_RESULTS_DIR>/ad_results.json`（本机缓存锁文件写入 `<JEPA_CACHE_DIR>/tmp/`）。

### 5.7 外部背景干扰强度冲击测试（对应 benchmarks 第 5 节）

```bash
JEPA_RESULTS_DIR="results/repro" python research/main_shock_drift.py
```

- **任务规模**：2 种冲击场景（第 4,000 步干扰振幅升至 3 倍；升至 5 倍且噪声升至 2 倍）× 2 种输入归一化（`base` / `rms`）× 3 种子，共 12 次 30,000 步训练。脚本自动跳过 `results/repro/` 中已完成项。
- **预期结果**：3 倍冲击组第 30,000 步 `linM` 约 `0.95～0.96`、`ARI` 约 `0.77～0.91`；5 倍 + 2 倍噪声冲击组 `linM` 维持在 `0.66～0.70`，远高于 0.125 基线。
- **输出文件**：`<JEPA_RESULTS_DIR>/main_shock_drift.json`（报告原始数据：`results/first_principles/main_shock_drift.json`）。

### 5.8 初始低干扰训练窗口定律（对应 benchmarks 第 6 节）

```bash
JEPA_RESULTS_DIR="results/repro" python research/scan_window_law.py
JEPA_RESULTS_DIR="results/repro" python research/analyze_window_law.py
```

- **任务规模**：`scan_window_law.py` 内置 87 组 `(beta, T, W)` 配置 × 4 种子 = 348 次训练；报告原始文件 `fp_window_law_scan.json` 共含 115 组配置、460 行记录（另含 W=0/10/20/30 小步数细网格补测）。
- **预计耗时**：全量 87 组网格在 RTX 4060 单卡上约需 **1.5～3 小时**。只想在 1 分钟内快速验证留出点 `beta=0.025` 的上升曲线，可运行下面这条命令（已在本机实测通过）：

```bash
PYTHONPATH=research python -c "from mode_gate_phase_transition import build_gate_world; from nucleation_window_test import WindowPureJEPA; w=build_gate_world('cuda', beta=0.025); g=WindowPureJEPA(w, win_steps=100, ctx=1, lag=4, hor=4, ema=0.99); [(g.win_buf.fill_(W), setattr(g, 'name', f'b0.025_w{W}'), print('W=', W, [round(g.run_job(4000, s)['lin_M'], 3) for s in (0,1,2,3)], flush=True)) for W in (50, 100, 150, 200)]"
```

- **本机实测 4 种子均值参考**：W=50 时 `linM≈0.128`，W=100 时 `0.314`，W=150 时 `0.655`，W=200 时 `0.732`；按 `analyze_window_law.py` 的半饱和插值定义（`L0 + 0.5*(Lc - L0)`）对应 `W_gain_half` 约 110～120 步。全量网格拟合公式 `W_half ≈ 0.0765 · beta^(-1.97)` 对留出点 `beta=0.025` 的预测为 `109.4`（幂律拟合）/ `110.4`（固定平方反比 `0.069/beta²`）步，全网格实测插值为 `117.7` 步。
- **窗口与总步数关系**：最佳窗口取决于绝对步数 `W`，总步数 `T` 从 2000 变到 8000 时最佳窗口步数基本不变（`beta=0.02` 时 W_peak 在 700～800 步区间）。

### 5.9 MNIST CNN-JEPA 图像基线（对应 benchmarks 第 7 节）

不重训直接核验 95.88% 全量探针结果（自动下载 MNIST 到 `data/`，复用仓库自带权重 `results/real_mnist_cnn_jepa.pt`）：

```bash
python -m pip install torchvision
python research/eval_cnn_jepa_full_probe.py --out results/repro/real_mnist_cnn_jepa_full_probe.json
```

预期输出 `probe_acc_all60k ≈ 0.9588`（CPU 特征提取加 600 轮线性探针拟合约 1～3 分钟）。

从头训练 20 轮基线：

```bash
python research/real_image_jepa_cnn.py --out results/repro/real_mnist_cnn_jepa.json --save-model results/repro/real_mnist_cnn_jepa.pt
```

预期：`probe_acc ≈ 0.952`（1 万标签拟合探针）；30 轮对照结果 `results/real_mnist_cnn_jepa_30ep.json` 为 `0.9628`。该图像基线脚本配置为 CNN-JEPA + EMA + VICReg 正则，与第 5.2～5.4 节合成基准的“纯 MSE 无正则”设定分开说明。

### 5.10 重绘报告图表与重新生成 Logo

```bash
# 按仓库自带原始 JSON 重新生成两张 U_dual 主图（写入 results/first_principles/）
python research/plot_ultimate_results.py

# 重新生成六边形 J 箭头 Logo、SVG 与社交预览横幅
python scripts/generate_logo.py
```

`plot_ultimate_results.py` 读取的文件名：`ultimate_drift_a.json`、`ultimate_drift_noanc_metrics.json`、`ad_results.json`、`main_shock_drift.json`、`ultimate_grid.json`、`ws_part_final4_0.json`。如需把新跑的结果用于绘图，将新跑得到的 `ultimate_grid.json` 和 `ultimate_drift_a.json` 复制到一份临时结果目录（并从 `results/first_principles/` 复制其余 4 个同名对照 JSON），然后设置 `JEPA_RESULTS_DIR` 指向该临时目录再运行脚本，生成的新 PNG 会写入该目录。

## 6. 国内镜像仓库

代码与标签同步托管于 Gitee：`https://gitee.com/jinchengjincheng/jepa-engine`（镜像仓库不含超过平台附件限制的超大单文件 Release，完整原始世界数据包以 GitHub Release `v0.5.0` 附件或 `research/rebuild_world_cache.py` 本地重建为准）。
