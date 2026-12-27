# -*- coding: utf-8 -*-
"""世界引擎物理体检：9 条，全过退出码 0。"""
import sys
import time

import numpy as np
import torch

from mjepa.world import World

OK = True


def check(name, cond, detail):
    global OK
    OK = OK and bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}: {detail}", flush=True)


def main():
    w = World(seed=0).reset(1)

    # 1 动作真的有后果
    base = w.get_state().numpy().copy()
    ends = []
    for a in range(5):
        c = w.clone()
        for _ in range(10):
            c.step(torch.full((1,), a, dtype=torch.long))
        ends.append(c.get_state().numpy()[0, :, 0:2] - base[0, :, 0:2])
    rms = min(float(np.sqrt(((ends[i] - ends[j]) ** 2).mean()))
              for i in range(5) for j in range(i + 1, 5))
    check('动作有后果', rms > 0.5, f'5 个动作各推 10 步，位移两两 RMS 最小值 {rms:.2f} 像素')

    # 2 摩擦有效
    c = World(mu=0.3, seed=1).reset(1)
    c.st[..., 0:2] = 32.0
    c.st[..., 2:4] = 2.0
    v0 = float(np.abs(c.st[..., 2:4]).sum())
    for _ in range(20):
        c.step(torch.zeros(1, dtype=torch.long))
    v1 = float(np.abs(c.st[..., 2:4]).sum())
    check('摩擦有效', v1 < 0.1 * v0, f'mu=0.3 不按动作推 20 步，速度 {v0:.2f} -> {v1:.4f}')

    # 3 无摩擦不卡死
    c = World(mu=0.0, seed=1).reset(1)
    c.st[..., 0:2] = np.array([[20, 20], [32, 32], [44, 44]], dtype=np.float32)
    c.st[..., 2:4] = 0.2
    v0 = float(np.linalg.norm(c.st[..., 2:4], axis=-1).sum())
    for _ in range(30):
        c.step(torch.zeros(1, dtype=torch.long))
    v1 = float(np.linalg.norm(c.st[..., 2:4], axis=-1).sum())
    check('无摩擦守恒', abs(v1 - v0) / v0 < 0.05, f'mu=0 推 30 步，速度和 {v0:.3f} -> {v1:.3f}')

    # 4 遮挡真实存在
    c = World(seed=2).reset(2000)
    st = c.get_state().numpy()
    d = np.linalg.norm(st[:, None, :, 0:2] - st[:, :, None, 0:2], axis=-1)
    hit = (np.min(np.where(np.eye(3, dtype=bool)[None], 1e9, d), axis=(1, 2)) < 4).mean()
    check('遮挡真实存在', hit > 0.05, f'2000 个随机初始状态里 {hit * 100:.1f}% 出现两物体中心距 < 4 像素')

    # 5 诱饵背景持续
    c = World(seed=3).reset(64)
    b0 = c._bg_frame().copy()
    c.step(torch.zeros(64, dtype=torch.long))
    b1 = c._bg_frame()
    r = float(np.corrcoef(b0.ravel(), b1.ravel())[0, 1])
    check('诱饵背景持续', r > 0.9, f'相邻两步背景层相关系数 {r:.4f}')

    # 6 单帧看不出速度
    c = World(seed=4, bg_fresh=0.0).reset(2)
    c.st[1] = c.st[0]
    c.bg[1] = c.bg[0]
    c.st[1, :, 2:4] += 3.0
    img = c.render()
    check('单帧看不出速度', torch.equal(img[0], img[1]), '位置相同速度不同的两个状态，画面逐像素相同')

    # 7 可复现
    a1 = World(seed=5).reset(16).sample_traj(16, 4)[0]
    a2 = World(seed=5).reset(16).sample_traj(16, 4)[0]
    check('可复现', torch.equal(a1, a2), f'同 seed 跑两次，{tuple(a1.shape)} 画面张量完全相等')

    slow = World(seed=7, vscale=1).reset(32)
    fast = World(seed=7, vscale=2).reset(32)
    check('速度尺度', np.array_equal(slow.st[..., :2], fast.st[..., :2])
          and np.array_equal(2 * slow.st[..., 2:], fast.st[..., 2:])
          and np.array_equal(fast.clone().reset(32).st, fast.reset(32).st), '只改变初速，克隆后重置也保留尺度')

    t0 = time.time()
    w = World(seed=6).reset(256)
    for _ in range(10):
        w.step(torch.randint(0, 5, (256,)))
    ms = (time.time() - t0) * 100
    check('速度', ms < 50, f'batch=256 推进一步+渲染 {ms:.1f} 毫秒')

    print('全部通过' if OK else '有体检没过')
    return 0 if OK else 1


if __name__ == '__main__':
    sys.exit(main())
