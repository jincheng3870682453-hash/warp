# -*- coding: utf-8 -*-
"""M-JEPA 底座核心：标准 JEPA 内核（编码器 + 预测矩阵 + EMA 慢老师，纯嵌入 MSE）加一层记忆。

预测对象是下一帧的编码 z；单帧看不出的东西（速度、被改的规则）装在短期记忆状态 s 里。
错题本 F 是运行态张量，不是 nn.Parameter，优化器碰不到，只在睁眼时写入。
记忆只作用在钥匙的低维投影上（r_mem 维），所以几十条经历就能把一条新规则学全并泛化到新位置。
编码器用前置归一化残差骨架：本仓库 L1 定律实测残差直连是纯 MSE 自举的结构必要件。
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n = nn.GroupNorm(1, c)
        self.c1 = nn.Conv2d(c, c, 3, 1, 1)
        self.c2 = nn.Conv2d(c, c, 3, 1, 1)

    def forward(self, h):
        x = F.silu(self.c1(self.n(h)))
        return h + F.silu(self.c2(x))


class MJEPA(nn.Module):
    def __init__(self, dz=128, dkey=512, r_mem=32, n_act=5, n_hor=3, memory_on=True):
        super().__init__()
        self.dz, self.dkey, self.r_mem, self.n_act, self.n_hor = dz, dkey, r_mem, n_act, n_hor
        self.memory_on = memory_on
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.SiLU())
        self.blocks = nn.Sequential(ResBlock(32), ResBlock(32))
        self.head = nn.Sequential(nn.AvgPool2d(2), nn.Flatten(), nn.Linear(32 * 8 * 8, dz))
        self.logit_a = nn.Parameter(torch.zeros(dz))
        self.Bmem = nn.Linear(dz, dz, bias=False)
        self.phi = nn.Linear(2 * dz + n_act + n_hor, dkey)
        self.S0 = nn.Parameter(torch.randn(dz, dkey) * dkey ** -0.5)
        self.idm = nn.Linear(2 * dz, n_act)
        self.teacher_enc = copy.deepcopy(nn.Sequential(self.stem, self.blocks, self.head))
        for p in self.teacher_enc.parameters():
            p.requires_grad_(False)
        self.register_buffer('Pkey', torch.linalg.qr(torch.randn(dkey, r_mem))[0])
        self.register_buffer('Fmem', torch.zeros(dz, r_mem))
        self.register_buffer('Hk', torch.zeros(r_mem, r_mem))
        self.register_buffer('bz', torch.zeros(dz, r_mem))

    def encode(self, obs):
        return self.head(self.blocks(self.stem(obs)))

    def target_encode(self, obs):
        with torch.no_grad():
            return self.teacher_enc(obs)

    def advance(self, s, z):
        """状态 = [当前帧编码, 记忆通道]。两者必须分开存放：混成一个向量会糊掉当前帧，实测比失忆版更差。"""
        if not self.memory_on:
            return torch.cat([z, torch.zeros_like(z)], -1)
        mem = s[..., self.dz:] if s.shape[-1] == 2 * self.dz else s
        m = torch.sigmoid(self.logit_a) * mem + self.Bmem(z)
        return torch.cat([z, m], -1)

    def observe(self, past, mode):
        """最近三次真实观测编码；signed 学习两次变化如何合并。不用想象帧更新它。"""
        first, prev, now = past
        if not self.memory_on:
            return self.advance(now, now)
        if mode == 'repeat':
            first = prev = now
        if mode in ('delta', 'signed'):
            # 正权只能平滑；允许各通道自行选择累积或相减。两种都不保留静态分量。
            gain = self.logit_a.sigmoid() if mode == 'delta' else (4 * self.logit_a).tanh()
            mem = self.Bmem(prev - first) * gain + self.Bmem(now - prev)
            return torch.cat([now, mem], -1)
        if mode not in ('raw', 'repeat'):
            raise ValueError(mode)
        s = self.advance(first, first)
        return self.advance(self.advance(s, prev), now)

    def key(self, s, act, h):
        """宽钥匙，h 是预测视野编号。多视野是直接跳到 h 步后，不是把模型往前滚 h 步——滚会正反馈发散。
        不做范数归一：本仓库证伪表实测模长归一会让预测幅度与目标脱钩、越训越飘。"""
        a1h = F.one_hot(act, self.n_act).to(s.dtype)
        h1h = F.one_hot(h, self.n_hor).to(s.dtype)
        return F.relu(self.phi(torch.cat([s, a1h, h1h], -1)))

    def mem_key(self, k):
        km = k @ self.Pkey
        return km / (km.norm(dim=-1, keepdim=True) + 1e-8)

    def predict_from_key(self, k):
        return k @ self.S0.t() + self.mem_key(k) @ self.Fmem.t()

    def predict(self, s, act, h):
        return self.predict_from_key(self.key(s, act, h))

    def loss(self, s, act, h, z_tgt, z_stu, lam_idm=0.1, lam_var=0.1, min_std=0.1):
        pred = self.predict(s, act, h)
        mse = F.mse_loss(pred, z_tgt)
        idm = F.cross_entropy(self.idm(torch.cat([pred, z_stu], -1)), act)
        var = F.relu(min_std - z_stu.std(0)).mean()
        return mse + lam_idm * idm + lam_var * var

    @torch.no_grad()
    def rollout(self, s, acts):
        """闭眼推演：只读记忆，一个数都不写。"""
        out = []
        for t in range(acts.shape[1]):
            z = self.predict(s, acts[:, t], torch.zeros_like(acts[:, t]))
            out.append(z)
            s = self.advance(s, z)
        return torch.stack(out, 1)

    @torch.no_grad()
    def ema_update(self, ema=0.99):
        for pt, ps in zip(self.teacher_enc.parameters(),
                          list(self.stem.parameters()) + list(self.blocks.parameters()) + list(self.head.parameters())):
            pt.mul_(ema).add_(ps, alpha=1.0 - ema)

    @torch.no_grad()
    def write(self, k, z_tgt, lam=0.999, delta=1e-2):
        """睁眼写入：把底座解释不了的残差，按钥匙的低维投影做一次带遗忘的最小二乘。"""
        km = self.mem_key(k)
        r0 = z_tgt - k @ self.S0.t()
        self.Hk.mul_(lam).add_(km.t() @ km)
        self.bz.mul_(lam).add_(r0.t() @ km)
        eye = torch.eye(self.r_mem, device=k.device)
        self.Fmem.copy_(torch.linalg.solve(self.Hk + delta * eye, self.bz.t()).t())

    @torch.no_grad()
    def reset_memory(self):
        for buf in (self.Fmem, self.Hk, self.bz):
            buf.zero_()
