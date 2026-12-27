"""同图分岔实验。训练只给普通视频，测试才配对；速度、加速度不进网络。"""
import json
from pathlib import Path

import numpy as np
import torch

from mjepa.core import MJEPA
from mjepa.train import DEV, HORIZONS
from mjepa.world import World

ROOT = Path(__file__).resolve().parents[1] / 'results'
SHORT = (1, 2, 4, 8)
TIMES = (-2, -1, 0, 1, 2, 4, 8, 16, 64)
TEST_SEED = 81017


def legacy(memory):
    name = '有记忆' if memory else '失忆对照'
    model = MJEPA(n_hor=4, memory_on=memory)
    model.load_state_dict(torch.load(ROOT / f'mjepa_{name}.pt', map_location='cpu', weights_only=True))
    assert model.Fmem.count_nonzero() == 0
    return model.eval().to(DEV)


def frames(w, count, times, task='velocity', paired=False, one_ball=False):
    """独立速度或独立加速度；t=0 相同，加速度题额外锁定 t=-1。远处墙按完全弹性折返。"""
    if task not in ('velocity', 'acceleration'):
        raise ValueError(task)
    n = count * (2 if paired else 1)
    w.reset(n)
    x = w.rng.uniform(14, 50, (n, 3, 2)).astype('f')
    v = np.clip(w.st[..., 2:], -2, 2).copy()
    a = np.zeros_like(v)
    if task == 'acceleration':
        v *= 0.65
        a[:] = w.rng.uniform(-0.45, 0.45, a.shape)
    if paired:
        x[count:] = x[:count]
        w.bg[count:] = w.bg[:count]
        if task == 'acceleration':
            v[count:] = v[:count]
        if one_ball:
            changed = w.rng.integers(0, 3, size=count)
            keep = np.arange(3)[None] != changed[:, None]
            hidden = v if task == 'velocity' else a
            hidden[count:][keep] = hidden[:count][keep]
    for t in times:
        pos = x + t * v + (t * (t + 1) / 2) * a
        if -2 <= t <= 4:
            assert pos.min() >= 4 and pos.max() <= 60
        w.st[..., :2] = pos if -2 <= t <= 4 else 64 - np.abs(pos % 128 - 64)
        w.shift = 0.25 * t
        image = w.render()
        if paired:
            same = (image[:count] == image[count:]).flatten(1).all(1)
            if t == 0 or (task == 'acceleration' and t == -1):
                assert same.all(), '当前图或锁定历史不一致'
            elif t in (-2, 4) and not one_ball:
                assert not same.any(), '历史或未来不可区分'
        yield image


@torch.no_grad()
def bank(model, n, seed, times=TIMES, task='velocity', paired=False, one_ball=False, bg=0., teacher=False):
    """先固定单帧编码，后续训练不重复跑卷积。配对数据形状 [2, N, D]。"""
    world = World(mu=0, e=1, bg_persist=bg, bg_fresh=0, vscale=1, seed=seed)
    chunks = {t: [] for t in times}
    for start in range(0, n, 256):
        count = min(256, n - start)
        images = frames(world, count, times, task, paired, one_ball)
        for t, image in zip(times, images):
            x = image.to(DEV)
            code = model.target_encode(x) if teacher and t > 0 else model.encode(x)
            chunks[t].append(code.view(2, count, -1) if paired else code)
    return {t: torch.cat(parts, dim=int(paired)) for t, parts in chunks.items()}


def metrics(pred, target):
    """二选一按单条预测打分；另算整对配对与差值误差，平局计半分。"""
    p, y = pred.double(), target.double()
    diff = y[0] - y[1]
    dp = p[0] - p[1]
    direct = (p - y).square().mean(-1)
    swapped = (p - y.flip(0)).square().mean(-1)
    margin = (dp * diff).sum(-1)
    denominator = diff.square().sum()
    assert denominator > 0 and torch.isfinite(p).all()
    return {'choice': float(.5 + .5 * (swapped - direct).sign().mean()),
            'match': float(.5 + .5 * margin.sign().mean()),
            'delta_skill': float(1 - (dp - diff).square().sum() / denominator),
            'mse': float(direct.mean()), 'swapped_mse': float(swapped.mean()),
            'equal_target_pairs': int((diff.square().sum(-1) == 0).sum())}


@torch.no_grad()
def old_exam(memory, n=2048):
    m = legacy(memory)
    z = bank(m, n, TEST_SEED, (-2, -1, 0, 4, 5), paired=True, teacher=True)
    s = m.observe([z[t].flatten(0, 1) for t in (-2, -1, 0)], 'raw')
    action = torch.zeros(2 * n, dtype=torch.long, device=DEV)
    direct = m.predict(s, action, action + HORIZONS.index(4)).view(2, n, -1)
    blind = m.rollout(s, action[:, None].expand(-1, 5))[:, -1].view(2, n, -1)
    return {'h4': metrics(direct, z[4]), 'roll5': metrics(blind, z[5])}


if __name__ == '__main__':
    torch.set_num_threads(2)
    for enabled in (False, True):
        print(enabled, json.dumps(old_exam(enabled)), flush=True)
