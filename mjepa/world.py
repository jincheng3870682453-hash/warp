# -*- coding: utf-8 -*-
"""像素世界引擎：3 个圆盘 + 可改的物理规则 + 持续诱饵背景 + 每步新噪声。

单帧看不出速度（隐藏变量）、物体互相遮挡、规则参数可改、能从同一状态分叉出反事实轨迹。
全部向量化，batch 维并行；随机数只走自带的 numpy Generator，同 seed 逐字节可复现。
"""
import os

import numpy as np
import torch

DEFAULT_VSCALE = float(os.environ.get('MJEPA_VSCALE', 1.0))

MASS = np.array([1.0, 1.5, 2.0], dtype=np.float32)
DIRS = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.float32)
SUB = 4
_OFF = np.arange(-4, 5, dtype=np.int32)
_PIX = np.arange(64, dtype=np.float32)
SHADE = (1.0, 0.7, 0.45)  # 三个物体亮度不同：没有身份标记，画面里分不出谁是谁，探针无从读起


class World:
    def __init__(self, mu=0.05, g=0.0, e=0.9, bg_persist=0.25, bg_fresh=0.05, seed=0, vscale=None):
        self.vscale = DEFAULT_VSCALE if vscale is None else float(vscale)
        self.mu, self.g, self.e = float(mu), float(g), float(e)
        self.bg_persist, self.bg_fresh = float(bg_persist), float(bg_fresh)
        self.seed = int(seed)
        self.batch, self.st, self.bg, self.shift = 0, None, None, 0.0
        self.rng = np.random.default_rng(self.seed)

    def reset(self, batch):
        """重置 batch 个世界的状态；随机流接着走，不重播（重播会让模型反复背同一批轨迹）。"""
        self.batch = int(batch)
        self.st = np.zeros((batch, 3, 4), dtype=np.float32)
        self.st[..., 0:2] = self.rng.uniform(10, 54, (batch, 3, 2))
        self.st[..., 2:4] = self.rng.normal(0, self.vscale, (batch, 3, 2)).astype(np.float32)
        t = self.rng.normal(0, 1, (batch, 8, 8)).astype(np.float32)
        self.bg = (t - t.mean(axis=(1, 2), keepdims=True)) / t.std(axis=(1, 2), keepdims=True)
        self.shift = 0.0
        return self

    def set_rule(self, **kw):
        for k, v in kw.items():
            if not hasattr(self, k):
                raise AttributeError(k)
            setattr(self, k, float(v))

    def get_state(self):
        return torch.from_numpy(self.st.copy())

    def clone(self):
        w = World(self.mu, self.g, self.e, self.bg_persist, self.bg_fresh, self.seed, self.vscale)
        w.batch, w.st, w.bg, w.shift = self.batch, self.st.copy(), self.bg.copy(), self.shift
        w.rng.bit_generator.state = self.rng.bit_generator.state
        return w

    def _wmat(self):
        """8×8 纹理到 64×64 的双线性权重矩阵，平移量烘进去。"""
        u = (_PIX + self.shift) / 8.0 - 0.5
        i0 = np.clip(np.floor(u).astype(np.int32), 0, 7)
        i1 = np.clip(i0 + 1, 0, 7)
        w = np.clip(u - i0, 0, 1).astype(np.float32)
        W = np.zeros((64, 8), dtype=np.float32)
        W[np.arange(64), i0] += 1 - w
        W[np.arange(64), i1] += w
        return W

    def _bg_frame(self):
        W = self._wmat()
        return np.matmul(np.matmul(W, self.bg), W.T)

    def _draw(self, img):
        b_idx = np.arange(self.batch)[:, None, None]
        for i in range(3):
            x, y = self.st[:, i, 0], self.st[:, i, 1]
            cols = np.clip(np.rint(x).astype(np.int32), 4, 59)[:, None] + _OFF[None, :]
            rows = np.clip(np.rint(y).astype(np.int32), 4, 59)[:, None] + _OFF[None, :]
            dx = (cols[:, None, :] - x[:, None, None]).astype(np.float32)
            dy = (rows[:, :, None] - y[:, None, None]).astype(np.float32)
            m = np.clip(3.5 - np.sqrt(dx * dx + dy * dy), 0.0, 1.0) * SHADE[i]
            cur = img[b_idx, rows[:, :, None], cols[:, None, :]]
            img[b_idx, rows[:, :, None], cols[:, None, :]] = cur * (1.0 - m) + m

    def render(self):
        img = self.bg_persist * self._bg_frame()
        if self.bg_fresh > 0:
            img = img + self.bg_fresh * self.rng.standard_normal((self.batch, 64, 64), dtype=np.float32)
        self._draw(img)
        return torch.from_numpy(np.ascontiguousarray(np.clip(img, 0, 1)[:, None]))

    def step(self, act):
        a = DIRS[np.asarray(act, dtype=np.int64)][:, None, :] * (0.5 / (MASS[None, :, None] * SUB))
        for _ in range(SUB):
            self.st[..., 2:4] += a
            self.st[..., 3] += self.g / SUB
            self.st[..., 2:4] *= 1.0 - self.mu / SUB
            self.st[..., 0:2] += self.st[..., 2:4] / SUB
            for ax in (0, 1):
                lo, hi = self.st[..., ax] < 0, self.st[..., ax] > 64
                pos = np.where(lo, -self.st[..., ax], self.st[..., ax])
                pos = np.where(hi, 128 - pos, pos)
                self.st[..., ax + 2] = np.where(lo | hi, -self.e * self.st[..., ax + 2], self.st[..., ax + 2])
                self.st[..., ax] = pos
        self.shift += 0.25
        return self.render()

    def sample_traj(self, batch, length, counterfactual=0):
        self.reset(batch)
        st0, bg0, shift0 = self.st.copy(), self.bg.copy(), self.shift
        obs, acts = [self.render()], []
        for _ in range(length):
            a = self.rng.integers(0, 5, batch)
            acts.append(a)
            obs.append(self.step(a))
        out_o, out_a = [torch.stack(obs, 1)], [torch.from_numpy(np.stack(acts, 1))]
        for k in range(counterfactual):
            w = self.clone()
            w.st, w.bg, w.shift = st0.copy(), bg0.copy(), shift0
            w.rng = np.random.default_rng(int(self.rng.integers(1 << 62)))
            o, a = [w.render()], []
            for _ in range(length):
                ak = w.rng.integers(0, 5, batch)
                a.append(ak)
                o.append(w.step(ak))
            out_o.append(torch.stack(o, 1))
            out_a.append(torch.from_numpy(np.stack(a, 1)))
        return torch.cat(out_o, 0), torch.cat(out_a, 0)
