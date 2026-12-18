# WARP / WARPJEPA 全量清单

这个仓库不是只放权重，而是把目前所有能公开的东西都放进来了：理论推导、失败实验、合成数据实验、真实 MNIST 图像实验、四模态统一训练包、全部原始结果 JSON、模型权重、测试、训练/评估/推理脚本、宣传文案和校验和。

## 1. 可安装多模态框架 `warpjepa/`

- `warpjepa/model.py`：VisionEncoder、TextEncoder、AudioEncoder、VideoEncoder、共享 predictor、EMA target。
- `warpjepa/data.py`：配对合成多模态数据集 + 外部 `.pt` 数据加载接口。
- `warpjepa/train.py`：训练、断点保存/恢复、线性探针、跨模态检索评估。
- `warpjepa/__main__.py`：`train | eval | predict` CLI。
- `pyproject.toml`：可 `pip install -e .`；命令 `warpjepa`。
- `configs/omni_smoke.json`：四模态 100 轮训练配置。
- `checkpoints/omni_jepa_smoke.pt`：训练好的四模态权重。
- 测试：`test_omni.py`。

## 2. 真实图像 JEPA（真实 MNIST）

- `research/real_image_jepa.py`：patch 版自监督 JEPA。
- `research/real_image_jepa_cnn.py`：CNN 版自监督 JEPA（当前最强：30 轮线性探针 96.28%，10k probe split；15 轮 95.21%；权重均在 `results/`）。
- `research/eval_cnn_jepa_full_probe.py`：用完整 60k 特征重训线性探针的复评脚本。
- 权重：
  - `results/real_mnist_cnn_jepa_30ep.pt`（30 轮，最新）
  - `results/real_mnist_cnn_jepa.pt`（15 轮）
  - `results/real_mnist_cnn_pilot.pt`（5 轮小试）
  - `results/real_mnist_jepa_model.pt`（patch 版）
- 原始结果：`results/real_mnist*.json`（忠实保留所有正负结果）。

## 3. 理论与 toy 实验

- `warp.py`：原始 WARP cell、BilinearActionCell、VICReg。
- `research/cawm-v0.1.md`、`cawm-theory-step1.md`、`cawm-p2-minimal.md`：提案、P1 线性高斯定理推导与数值核验、P2 反例。
- `research/verify_p1.py`、`verify_p2.py`：纯 numpy 数值核验。
- `research/cawm_experiment.py`、`warp_ablation.py`、`warp_mixed_observation.py`、`warp_regularizers.py`：对齐/混合观测消融、纯 JEPA、SIGReg、INTACT 风格动作头等。
- `research/*summarize*.py`：所有表格/CSV 汇总脚本。
- `results/`：全部原始 JSON/CSV/SVG/Markdown 实验记录，包括负面结果。

## 4. 测试（当前全部通过）

```bash
python -m unittest discover -s . -p "test_*.py" -v
```

- `test_warp.py`：WARP 原始单元测试
- `test_bilinear_warp.py`：双线性混合观测 cell
- `test_regularizers.py`：SIGReg / canonical capacity / SADL bridge
- `test_omni.py`：统一多模态包前向、反向、模态 dropout、checkpoint、训练冒烟

## 5. 文档与宣传

- `README.md`：总览与最新数据
- `technical-report.md`：完整技术报告
- `warp-article-zh.md`、`x-post-zh.md`、`x-post-en.md`、`x-thread-zh.md`：中英文推文/文章草稿
- `results/v03_summary.md`、`results/v04_followup.md`：阶段汇总
- `LICENSE`（MIT）、`requirements.txt`、`SHA256SUMS`（本清单全部文件校验和）

## 6. 数据说明

MNIST 原始数据不重复提交到 git（公开数据集，脚本 `torchvision.datasets.MNIST` 自动下载到 `data/`）；统一多模态包内置生成器可直接复现实验。所有第三方参考仓库（SADL/INTACT/LeWM/V-JEPA2）只作为公开来源调研，未把其源码打包进本仓库；我们自己的独立重实现放在 `warpjepa/` 与 `research/warp_regularizers.py`，原仓库地址与许可证在其 README 中注明。
