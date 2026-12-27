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

    def linear(self, k, h=None):
        """末层的线性部分。h 给按跨度分头的子类用；这里跨度已经编进钥匙，用不到。"""
        return k @ self.S0.t()

    def predict_from_key(self, k, h=None):
        return self.linear(k, h) + self.mem_key(k) @ self.Fmem.t()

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
    def write(self, k, z_tgt, lam=0.999, delta=1e-2, h=None):
        """睁眼写入：把底座解释不了的残差，按钥匙的低维投影做一次带遗忘的最小二乘。"""
        km = self.mem_key(k)
        r0 = z_tgt - self.linear(k, h)
        self.Hk.mul_(lam).add_(km.t() @ km)
        self.bz.mul_(lam).add_(r0.t() @ km)
        eye = torch.eye(self.r_mem, device=k.device)
        self.Fmem.copy_(torch.linalg.solve(self.Hk + delta * eye, self.bz.t()).t())

    @torch.no_grad()
    def reset_memory(self):
        for buf in (self.Fmem, self.Hk, self.bz):
            buf.zero_()


class WideMJEPA(MJEPA):
    """宽钥匙分跨度头：位置预测修好后的正式推理路径。末层不走梯度，由 refit.solve 在冻结编码器上一次解出。

    钥匙 = [z(-2), z(-1), z(0), relu(phi([s, 动作, 跨度]))]。三帧原始嵌入是线性跳连，末层不必绕道 phi 就能表达线性外推。
    每个跨度一套末层 S0[n_hor, dz, 3*dz + dkey]；装上解好的残差头后，预测再加当前帧嵌入 s[..., :dz]。
    三帧原始嵌入从 s 里拆不出来（signed 记忆已是 Bmem 混合后的量），所以 key / predict / loss / rollout 多一个 past 参数。
    纹理抑制是像素层的数据先验，不进这里：有背景时先 bgfit.suppress 再 encode。
    """

    def __init__(self, dz=128, dkey=512, r_mem=32, n_act=5, n_hor=4, memory_on=True):
        super().__init__(dz, dkey, r_mem, n_act, n_hor, memory_on)
        self.dk = 3 * dz + dkey
        self.residual = False
        self.S0 = nn.Parameter(torch.zeros(n_hor, dz, self.dk))
        self.register_buffer('Pkey', torch.zeros(self.dk, r_mem))

    @classmethod
    def from_base(cls, m):
        """从训练好的 MJEPA 出发：末层在原始嵌入那段补零、四个跨度共用原 S0，预测与原模型相同。"""
        w = cls(m.dz, m.dkey, m.r_mem, m.n_act, m.n_hor, m.memory_on).to(next(m.parameters()).device)
        with torch.no_grad():
            own = w.state_dict()
            for name, value in m.state_dict().items():
                if name == 'S0':
                    value = torch.cat([value.new_zeros(m.dz, 3 * m.dz), value], 1).expand(w.n_hor, -1, -1)
                elif name == 'Pkey':
                    value = torch.cat([value.new_zeros(3 * m.dz, m.r_mem), value], 0)
                own[name].copy_(value)
        w.requires_grad_(any(p.requires_grad for p in m.parameters()))
        return w

    def set_head(self, weights):
        """装上解好的分跨度残差头：n_hor 个 [dz, 3*dz + dkey] 矩阵，即 refit.solve 的输出。
        解出来的头已经包含底座的全部解释（拟合时也没用错题本），所以错题本清零；之后的 write 在这个头上继续记。"""
        stacked = torch.stack([torch.as_tensor(v, device=self.S0.device, dtype=self.S0.dtype) for v in weights])
        assert stacked.shape == self.S0.shape
        self.S0.data.copy_(stacked)
        self.residual = True
        self.reset_memory()
        return self

    def get_extra_state(self):
        return {'residual': self.residual}

    def set_extra_state(self, state):
        self.residual = bool(state['residual'])

    @classmethod
    def load(cls, path, device='cpu'):
        """读 WideMJEPA 自己的检查点（dict(model=..., horizons=...)）。底座检查点走 from_base。"""
        data = torch.load(path, map_location='cpu', weights_only=True)
        model = cls(n_hor=len(data['horizons']))
        model.load_state_dict(data['model'])
        return model.eval().to(device)

    def key(self, s, act, h, past=None):
        """past 是三帧原始嵌入 [z(-2), z(-1), z(0)]，批维同 s（s 多出的跨度维自动广播）。
        没装残差头时可以不给：原始嵌入段补零，钥匙与底座等价。"""
        k = super().key(s, act, h)
        if past is None:
            if self.residual:
                raise ValueError('残差头需要三帧原始嵌入 past')
            return torch.cat([k.new_zeros(*k.shape[:-1], 3 * self.dz), k], -1)
        raw = torch.cat(past, -1)
        raw = raw.reshape(*raw.shape[:-1], *([1] * (k.ndim - raw.ndim)), 3 * self.dz)
        return torch.cat([raw.expand(*k.shape[:-1], 3 * self.dz), k], -1)

    def linear(self, k, h):
        """按跨度选末层。h 是整数或与钥匙批维同形的索引。用 one_hot 乘而不是 gather 权重：gather 会给每条样本搬一份矩阵进显存。"""
        sel = F.one_hot(torch.as_tensor(h, device=k.device), self.n_hor).to(k.dtype)
        return sum(sel[..., j:j + 1] * (k @ self.S0[j].t()) for j in range(self.n_hor))

    def predict(self, s, act, h, past=None):
        p = self.predict_from_key(self.key(s, act, h, past), h)
        return p + s[..., :self.dz] if self.residual else p

    def predict_from_past(self, past, mode='signed'):
        """常用入口：三帧原始嵌入直接得到四个跨度的预测 [N, n_hor, dz]。"""
        s = self.observe(past, mode)[:, None].expand(-1, self.n_hor, -1)
        h = torch.arange(self.n_hor, device=s.device).expand(s.shape[0], -1)
        return self.predict(s, torch.zeros_like(h), h, past)

    def loss(self, s, act, h, z_tgt, z_stu, past=None, lam_idm=0.1, lam_var=0.1, min_std=0.1):
        pred = self.predict(s, act, h, past)
        mse = F.mse_loss(pred, z_tgt)
        idm = F.cross_entropy(self.idm(torch.cat([pred, z_stu], -1)), act)
        var = F.relu(min_std - z_stu.std(0)).mean()
        return mse + lam_idm * idm + lam_var * var

    @torch.no_grad()
    def rollout(self, s, acts, past):
        """闭眼推演：想象帧滚进记忆，也滚进三帧历史（同 innovation.simulate 的做法）。"""
        out = []
        for t in range(acts.shape[1]):
            z = self.predict(s, acts[:, t], torch.zeros_like(acts[:, t]), past)
            out.append(z)
            s = self.advance(s, z)
            past = [past[1], past[2], z]
        return torch.stack(out, 1)

    @torch.no_grad()
    def write(self, k, z_tgt, lam=0.999, delta=1e-2, h=None, now=None):
        """睁眼写入。装了残差头时先把当前帧嵌入 now 从目标里减掉，剩下的交给底座的带遗忘最小二乘。"""
        super().write(k, z_tgt - now if self.residual else z_tgt, lam, delta, h)
