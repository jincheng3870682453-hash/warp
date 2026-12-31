# 更新日志（Changelog）

本文件记录 JEPA Engine（仓库原名 WARP / WARPJEPA）的版本演进与实验里程碑。项目当前处于研发测试阶段，已完成初步测试。

格式遵循日期与模块版本编号。

---

## [0.5.0] - 2026-12-26 — 通用 JEPA 引擎定位与自校准机制

### 新增
- 项目定位升级为 **JEPA Engine（通用 JEPA 引擎）**，当前阶段标注为研发测试（已完成初步测试）。
- 新增 `research/bootstrap/ultimate_res_jepa.py`：实现 `U_dual` 双通路残差编码器 `UltimateResJEPA`（瞬时支路处理当前帧，历史支路处理过去 8 帧，潜空间相加融合），以及可配置的自校准参考模块，并提供精确复现入口 `grid_a` 与 4 种子 `drift_a`。
- 新增自校准参考模块对照平台 `research/bootstrap/ad_self_correct.py`：支持直接快照对齐、正交普鲁克斯特斯（Procrustes）对齐、均值/协方差矩锚定以及基于内部几何指标的 PI 闭环反馈控制。
- 新增外部干扰强度冲击测试脚本 `research/bootstrap/main_shock_drift.py` 与多视野预测实验平台 `research/search/ws_core.py`。
- 新增结果图 `fp_drift_self_correction.png` 与 `fp_ultimate_arch_benchmark.png`；`docs/benchmarks.md` 收录仓库全部 26 张结果图（25 张 PNG 与 1 张 SVG）及逐图机制说明。
- 新增本地复现指南 `docs/reproduction.md` 与世界缓存确定性重建工具 `research/dynamics/rebuild_world_cache.py`、全量缓存清单 `world_cache_manifest.json`（32 个原始世界缓存均通过张量内容哈希一致性核验）。
- 新增经验定律与假设裁决文档 `docs/laws_and_hypotheses.md`：汇总 10 条已验证定量规律与机制特性（含 EMA 平台与骨架耦合、`linM` 与 `ARI` 解耦、可观测性-自举解耦、窗口平方反比标度、过早锚定锁定等），分类列出被证实、被推翻/收窄与阴性的驱动假设，以及 7 项尚未验证的待证命题；同步校准 `benchmarks.md` 中 EMA 平台区间与弱信号下锚样本均值表述。
- 新增 Logo 生成脚本 `scripts/generate_logo.py`，替换为蓝青渐变六边形 J 箭头徽章 Logo，同步更新 `assets/logo.png`、`assets/logo.svg` 与社交预览横幅 `assets/social-preview.png`。

### 测试结果
- `U_dual` 在固定超参数（纯 MSE、EMA=0.99、`hor=4`）下完成跨世界测试：
  - `beta=0.1`、4,000 步：3 个随机世界共 12 次测试平均 `linM=0.993`、`ARI=0.987`。
  - `beta=0.05`、4,000 步：平均 `linM=0.975`、`ARI=0.903`。
  - `beta=0.03`、8,000 步：平均 `linM=0.953`、`ARI=0.664`。
  - `beta=0.02`、16,000 步：8 个测试全部形成高纯度簇，平均 `linM=0.922`、`ARI=0.751`。
- 完成 100,000 步长时程测试：未启用自校准时 `ARI` 从第 4,000 步的 0.969 降至 0.206（`linM` 仍为 0.948）；启用自校准参考模块后 `ARI` 保持在 0.901，`linM` 达 0.982。
- 干扰强度突变测试：背景干扰振幅中途提升至 3 倍后，模型保持 `linM 0.95+` 与 `ARI 0.82~0.91`。
- 45 个仓库单元测试全部通过。

### 变更
- 开源协议由 MIT 更换为 **MITNC-1.0（MIT + NO CLAUDE License）**，禁止 Anthropic 及其关联方将本仓库内容用于任何用途，版权人署名为 `jincheng3870682453-hash`。
- `pyproject.toml` 版本号更新为 `0.5.0`，更新包描述、许可证字段、多组 `keywords` 关键词与项目链接（仓库、更新日志、Releases）。
- 移除文档中的过渡性实验代号与口语化表述，统一采用工程术语（模态信号强度 `beta`、背景干扰 decoy、线性探针准确率 `linM`、聚类纯度 ARI），精简 README 并将详细数据与复现步骤移至链接详情页。
- 核心实验脚本中的硬编码绝对路径改为按脚本位置解析仓库根目录，并支持 `JEPA_CACHE_DIR`、`JEPA_RESULTS_DIR`、`ULT_OUT` 环境变量重定向，外部机器 clone 后可直接运行。
- MNIST 图像基线探针结果按拟合样本量标明统计口径（1 万标签探针 95.21%、6 万样本探针 95.88%、30 轮模型 1 万标签探针 96.28%），全量探针脚本 `research/vision/eval_cnn_jepa_full_probe.py` 改为命令行参数与相对路径。
- GitHub Release `v0.5.0` 附带单个完整原始数据压缩包 `jepa-engine-full-v0.5.0.tar.gz`（附 `SHA256SUMS.txt` 校验文件），GitHub 仓库配置多组 Topics 标签；代码与 `v0.5.0` 标签同步至 Gitee 镜像仓库 `jinchengjincheng/jepa-engine`。

---

## [0.4.0] - 2026-12-25 — 残差编码结构自举

### 新增
- 发布 `PreLNResEnc` 前置 LayerNorm 残差编码器与零件消融实验（`research/bootstrap/arch_endogenous_v1.py`、`research/bootstrap/ablate_res_ln.py`）。
- 确认在单标准 EMA=0.99 目标编码器与纯 MSE 损失下，带残差直连的编码器即可实现自举，解除了对 `EMA≥0.999` 超慢目标编码器的依赖。
- 生成结构图与消融曲线 `fp_arch_v2_structure.png`、`fp_arch_optimization.png`。

### 测试结果
- `beta=0.1`、4,000 步：`linM=0.993`、`ARI=0.987`；`beta=0.05`、4,000 步：`linM=0.953`、`ARI=0.899`。
- 消融数据确认：残差直连为自举的必要结构件，LayerNorm 用于提升稳定性；单独添加 LayerNorm 的 MLP 在该测试环境下 `linM` 维持在约 0.12。

---

## [0.3.0] - 2026-12-25 — 自举相变机制与窗口定律

### 新增
- 建立隐藏模态调制与强干扰混合的基准环境（`research/dynamics/mode_gate_phase_transition.py`），包含 128 维正交投影观测与 `base_x_nodecoy` 分量接口。
- 完成初始低干扰训练窗口（前 `W` 步降低干扰，之后恢复满强度）训练实验与双环境交叉评估。
- 完成窗口期前 600 步每 25 步的内部状态解剖（`research/bootstrap/dissect_window_dynamics.py`）。
- 完成 87 组参数网格扫描与 `W=0/10/20/30` 小步数细网格补测（共 460 次独立训练），拟合经验公式 `W_half ≈ 0.0765 · beta^(-1.97)`。
- 发现目标编码器慢速更新区间（`EMA = 0.999 ~ 0.9995`）可在普通 MLP 骨架下支持自举结晶，并测得 `EMA=1.0` 完全冻结时的对照表现。

---

## [0.2.0] - 2026-12-18 — 多模态框架与视觉基线扩展

### 新增
- 发布可安装的 `warpjepa` Python 包（v0.1），支持视觉、文本、音频三种模态联合训练，配套配置文件、命令行 `train` / `eval` 接口、检查点保存与 GitHub Actions CI。
- 后续扩展视频编码器与跨模态对比对齐模块。
- 新增真实图像 CNN-JEPA 基线：冻结线性探测准确率 95.88%（177k 参数，CPU 无标签训练），30 轮训练后 MNIST 测试准确率达 96.28%。
- 提供 Windows RTX 4060 一键安装与训练脚本（`scripts/local_pc/`）。

---

## [0.1.0] - 2026-12-15 — 早期理论与原型

- 建立早期 WARP 单元与 CAWM 原型实验，包含 SADL/INTACT 机制复现、混合观测双线性单元消融实验、SIGReg 与动作辅助项对照研究。
- 整理早期理论笔记与研究汇总文档 `docs/technical-report.md`。
