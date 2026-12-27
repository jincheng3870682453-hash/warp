# 正式推理路径复验：core.WideMJEPA 跑出的数字与 solve_v1 一致

复跑：在仓库根目录执行

```powershell
. .\scripts\local_pc\env_local.ps1
.\.venv\Scripts\python.exe -u -m mjepa.solve solve_v2
.\.venv\Scripts\python.exe -m mjepa.solve_report solve_v2
```

## 做了什么

宽钥匙分跨度头从 `solve.py` 的本地计算搬进 `core.py`，成为正式推理路径 `WideMJEPA`：

- 钥匙 = `[z(-2), z(-1), z(0), relu(phi([s, 动作, 跨度]))]`，每个跨度一套末层 `S0[n_hor, dz, 896]`。
- `WideMJEPA.from_base(m)` 从训练好的底座出发，末层在原始嵌入段补零，预测与底座相同；`set_head()` 装上 `refit.solve` 解出的残差头；`load()` 读单文件检查点 `wide_s{seed}.pt`。
- `solve.py` 多跑一组 `wide`，与 `per`（本地岭回归头）用同一组权重。

## 结果

| 对比 | 结果 |
|---|---|
| v2 的 shared / per 组 vs v1 同名组（9 行 × 496 个数） | 逐值相同，复跑确定 |
| v2 的 wide 组 vs v1 的 per 组（每种子 496 个数） | 最大差 1.7e-6 px |
| 判据 | 与 solve_v1 相同：干净留出集 14/16，有背景 4/4 |

## 与"逐位不变"的出入

- `from_base` 后的预测与底座不是逐位相同：钥匙从 512 维变 896 维，矩阵乘的累加顺序变了，最大差 2.7e-7（记忆通路非零时也是这个量级）。
- 底座 `MJEPA` 本身的行为逐位不变：改动前后的 `core.py` 在三个种子上对比，预测、写入记忆、rollout 全部 `torch.equal`。
- `set_head` 会把错题本 `Fmem` 清零。解出来的头拟合时没用错题本，底座若带着非零 `Fmem` 直接装头，预测会多出一项（实测最大差约 1.0）。装头之后的 `write` 在新头上继续记。

## 没有评测的部分

- 纹理抑制仍由调用方做：`m.encode(bgfit.suppress(obs))`，没进 core。
- `WideMJEPA.rollout`（想象帧滚进三帧历史）只做了形状和有限性冒烟。

## 产物

`scores.json`、`head_s{0,1,2}.pt`（岭回归权重）、`wide_s{0,1,2}.pt`（`WideMJEPA.load` 直接读的单文件检查点）。
