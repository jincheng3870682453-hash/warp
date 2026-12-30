"""对齐公平实验目标的双背景 JEPA 训练。

这条路径把 ``research.bg_invariant_fair.py`` 中已经验证过的
``cross_norm`` 定义迁移到主流水线使用的 ``MJEPA`` 底座。它刻意不使用
``signed`` 差分、当前帧跳连或主流水线旧的静态轨迹缓存。

每个训练批次都从同一个物理世界复制出两个视图。两个视图共享动作和
物理状态，各自拥有独立的持续背景和相同强度的新鲜噪声。状态通过
``advance`` 逐帧更新，预测器直接预测未来嵌入。交叉目标按目标教师嵌入
各维的批内标准差归一化，标准差下限是 0.05。防塌缩项作用于对应未来
时刻的学生嵌入，权重是 0.1。

本文件只定义训练路径和检查点格式，不会在导入时启动训练。

用法示例（需要明确执行时才会开始训练）::

    . .\\scripts\\local_pc\\env_local.ps1
    .\\.venv\\Scripts\\python.exe -m mjepa.crossview_aligned aligned_v1

生成的检查点使用 ``mode='advance_cross_norm'`` 和 ``skip=False``。当前
``mjepa.solve`` 仍只接受旧的 ``signed + skip`` 检查点，因此接入正式
WideMJEPA 评测需要后续单独更新评测入口。
"""

import json
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

from mjepa.core import MJEPA
from mjepa.forks import ROOT, SHORT
from mjepa.train import DEV
from mjepa.world import World


# 使用正式评测的跨度槽位，损失定义仍与公平实验的 cross_norm 相同。
HORIZONS = SHORT
BATCH = 32
STEPS = 600
MU = 0.05
BG = 0.25
FRESH = 0.05
EMA = 0.99
LR = 1.5e-3
STD_FLOOR = 0.05
VAR_FLOOR = 0.1
VAR_WEIGHT = 0.1
SEEDS = (0, 1, 2)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def independent_view(world, seed):
    """复制物理状态，换背景和随机流，保留与 A 相同的新鲜噪声强度。"""
    view = world.clone()
    view.bg = np.random.default_rng(seed + 1_000_003).normal(
        size=world.bg.shape).astype(np.float32)
    view.bg = (view.bg - view.bg.mean(axis=(1, 2), keepdims=True)) / view.bg.std(
        axis=(1, 2), keepdims=True)
    # 物理状态已经复制，独立随机流只影响新鲜噪声的具体实现。
    view.rng = np.random.default_rng(seed + 2_000_003)
    view.bg_fresh = world.bg_fresh
    return view


def batch_traj(seed, length, batch=BATCH):
    """生成同物理轨迹的 A/B 视图和共享动作。"""
    a = World(mu=MU, seed=seed, bg_persist=BG, bg_fresh=FRESH,
              vscale=1).reset(batch)
    b = independent_view(a, seed)
    oa, ob, acts = [a.render()], [b.render()], []
    for _ in range(length):
        # The formal WideMJEPA route has no action input and predicts with
        # action index zero.  Use the same zero-action physics during training
        # so the learned route and the evaluation route have matching inputs.
        act = np.zeros(batch, dtype=np.int64)
        acts.append(act)
        a.step(act)
        b.step(act)
        oa.append(a.render())
        ob.append(b.render())
    return (torch.stack(oa, 1).to(DEV), torch.stack(ob, 1).to(DEV),
            torch.from_numpy(np.stack(acts, 1)).to(DEV))


def normalized_future_loss(model, state, action, horizon, target, student):
    """一个方向、一个跨度的标准化未来嵌入损失。"""
    pred = model.predict(state, action, horizon)
    target = target.detach()
    scale = target.std(0).clamp_min(STD_FLOOR)
    mse = ((pred - target) / scale).square().mean()
    # 方差项必须读取同一未来时刻的学生嵌入，不能改成上下文最后一帧。
    variance = torch.relu(VAR_FLOOR - student.std(0)).mean()
    return mse + VAR_WEIGHT * variance


def train(seed, steps=STEPS):
    """按对齐定义训练一个底座模型。"""
    torch.manual_seed(seed)
    model = MJEPA(n_hor=len(HORIZONS)).to(DEV)
    # IDM 不属于本实验的目标，显式冻结以避免后续改动悄悄引入它。
    model.idm.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
    for step in range(steps):
        # Warm up the recurrent state with a three-frame context.  The
        # resulting state is the same one used by the formal WideMJEPA route
        # for a context ``[-2, -1, 0]``.  Keep five prediction windows per
        # batch after moving the first forecast to t=2.
        oa, ob, action = batch_traj(700000 + 10000 * seed + step,
                                    max(HORIZONS) + 6)
        n, length = oa.shape[0], oa.shape[1] - 1
        za = model.encode(oa.reshape(-1, 1, 64, 64)).reshape(n, length + 1, -1)
        zb = model.encode(ob.reshape(-1, 1, 64, 64)).reshape(n, length + 1, -1)
        ta = model.target_encode(oa.reshape(-1, 1, 64, 64)).reshape(n, length + 1, -1)
        tb = model.target_encode(ob.reshape(-1, 1, 64, 64)).reshape(n, length + 1, -1)

        # 从三帧上下文连续推进，预测时不使用 signed observe 或当前帧跳连。
        state_a = model.advance(za[:, 0], za[:, 0])
        state_a = model.advance(state_a, za[:, 1])
        state_a = model.advance(state_a, za[:, 2])
        state_b = model.advance(zb[:, 0], zb[:, 0])
        state_b = model.advance(state_b, zb[:, 1])
        state_b = model.advance(state_b, zb[:, 2])
        loss, count = 0.0, 0
        for t in range(2, length - max(HORIZONS) + 1):
            for hi, horizon in enumerate(HORIZONS):
                h = torch.full((n,), hi, dtype=torch.long, device=DEV)
                loss = loss + normalized_future_loss(
                    model, state_a, action[:, t], h, tb[:, t + horizon], za[:, t + horizon])
                loss = loss + normalized_future_loss(
                    model, state_b, action[:, t], h, ta[:, t + horizon], zb[:, t + horizon])
                count += 1
            state_a = model.advance(state_a, za[:, t + 1])
            state_b = model.advance(state_b, zb[:, t + 1])

        loss = loss / (2 * count)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        model.ema_update(EMA)
        if (step + 1) % 300 == 0 or step + 1 == steps:
            print(f'cross_norm aligned seed={seed} step={step + 1} '
                  f'loss={float(loss):.5f} zstd={float(za.std()):.3f}', flush=True)
    return model.eval()


def main(dest='crossview_aligned_v1', steps=STEPS):
    """训练并保存对齐路径的检查点。"""
    if not dest or Path(dest).name != dest or dest in ('.', '..'):
        raise ValueError(dest)
    torch.set_num_threads(2)
    out = ROOT / dest
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    config = {
        'objective': 'cross_norm_advance_direct',
        'horizons': HORIZONS,
        'steps': steps,
        'batch': BATCH,
        'seeds': SEEDS,
        'mu': MU,
        'bg_persist': BG,
        'bg_fresh': FRESH,
        'std_floor': STD_FLOOR,
        'variance_floor': VAR_FLOOR,
        'variance_weight': VAR_WEIGHT,
        'mode': 'advance_cross_norm',
        'skip': False,
        'context_init': 'advance over first three frames',
        'trajectory_actions': max(HORIZONS) + 6,
        'forecast_start': 2,
        'actions': 'zero',
        'ema': EMA,
        'lr': LR,
        'optimizer': 'AdamW weight_decay=1e-4 clip=2',
        'device': torch.cuda.get_device_name() if DEV == 'cuda' else DEV,
        'torch': str(torch.__version__),
        'numpy': np.__version__,
    }
    rows = []
    for seed in SEEDS:
        model = train(seed, steps=steps)
        path = out / f'advance_s{seed}.pt'
        torch.save({'model': model.state_dict(), 'seed': seed,
                    'horizons': HORIZONS, 'mode': 'advance_cross_norm',
                    'skip': False, 'config': config}, path)
        rows.append({'seed': seed, 'checkpoint': path.name, 'sha256': digest(path)})
        (out / 'scores.json').write_text(
            json.dumps({'config': config, 'runs': rows,
                        'elapsed_s': round(time.perf_counter() - start, 2)},
                       indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'== aligned cross_norm seed {seed} '
              f'{round(time.perf_counter() - start, 1)}s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'crossview_aligned_v1',
         int(sys.argv[2]) if len(sys.argv) > 2 else STEPS)
