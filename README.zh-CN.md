# JEPA Engine

给模型三帧视频，预测接下来的运动。[English](README.md)

两颗白球都在往右走，其中一颗马上要掉头。你押 A 还是 B？

用手指挡住第一列，线索就全没了。

![两段视频都放大到白球附近，只有第一列不同。哪颗球会掉头？](assets/social-preview.png)

<details>
<summary><strong>看接下来的八帧</strong></summary>

![模拟器里的真实后续：A 向右加速，B 减速后向左折返。](assets/turnback.gif)

**B 会掉头。** 盯着黄色刻度，看两颗球每一步向右走了多远：

| 片段 | 第一步 | 第二步 |
| :--- | ---: | ---: |
| A | 0.13 像素 | 0.54 像素 |
| B | 0.95 像素 | 0.54 像素 |

A 在加速，B 在刹车。第一帧，两颗球的横坐标只差 **0.83 像素**。从最后一帧再往后走八帧，差距拉到 **29.74 像素**。

图里放大了[模拟视频](scripts/generate_logo.py)中最亮的一颗球。模型看到的是完整的 64 × 64 三球画面。

</details>

## 换模型来猜

**往后看八帧，JEPA Engine 配对正确率为 90.6%。** 使用同样三帧特征的线性预测器拿到 82.7%。

我们做了 1,024 对三球加速度视频。每对视频的最后两帧逐像素相同，第一帧才看得出运动趋势的差别。

模型每次只看一段视频，预测未来画面的表征。评分时才拿出两个真实结局，把两种配法都试一遍，总平方误差小的胜出，平局记半分。

| 配对正确率 | 4 帧后 | 8 帧后 |
| :--- | ---: | ---: |
| 照抄最后一帧 | 50.0% | 50.0% |
| 三帧线性预测器 | 98.1% | 82.7% |
| **JEPA Engine · WideMJEPA** | **99.1%** | **90.6%** |

再看距离。八帧后，照抄最后一帧的误差是 **6.39 像素**，WideMJEPA 是 **4.24 像素**。这里量的是三球亮度加权重心的每轴均方根误差。距离和配对成绩都取三个模型种子的平均值。

[原始分数](results/solve_v2/scores.json) · [评分代码](mjepa/forks.py) · [模型权重](results/solve_v2)

## 复算成绩

只需要 Python 3.10 或更高版本。看输出中 `h4` 和 `h8` 下的 `mean_of_seeds` → `match`。

```bash
git clone --single-branch --branch wide-key-head https://github.com/jincheng3870682453-hash/warp.git
cd warp
python -m mjepa.frozen_archive results/solve_v2/scores.json
```

安装 PyTorch 项目并运行运动预测相关单元测试：

```bash
python -m pip install -e .
python -m unittest test_mjepa_solve test_mjepa_frozen test_mjepa_frozen_readout
```

## 模型怎样预测

[训练](mjepa/scratch.py)只用普通视频。配对题留到测试时再出。坐标、速度、加速度只用于生成画面和独立标定、评分。

[WideMJEPA](mjepa/core.py) 把三帧各自的表征和运动特征一起交给预测头。编码器冻结后，分别为 1、2、4、8 帧[拟合预测头](mjepa/solve.py)。预测第八帧时，模型一次给出结果。

## 其他实验

- [从强干扰里分辨微弱信号](docs/benchmarks.md)：信号强度 β = 0.05 时，隐藏模态的线性探针准确率为 **97.5%**，覆盖三个模拟世界，每个世界四个种子。
- [WARP 的双开关实验](warp-article-zh.md)：只看状态怎么变，能学出哪个开关控制哪个计数器吗？
- [多模态训练](warpjepa/)：视觉、文本、音频和视频编码器，以及[配置示例](configs/omni_smoke.json)。

[复现指南](docs/reproduction.md) · [技术报告](technical-report.md) · [实验数据](https://github.com/jincheng3870682453-hash/warp/releases/tag/v0.5.0) · [更新记录](CHANGELOG.md) · [许可证 MITNC-1.0](LICENSE)
