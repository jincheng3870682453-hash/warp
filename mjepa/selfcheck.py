# -*- coding: utf-8 -*-
"""M-JEPA 静态自检：接线、梯度断路、错题本数学、做梦不写记忆。只跑几秒，不训练。

用法：python -m mjepa.selfcheck [记忆维度 r_mem] [每条规则写入条数]
"""
import sys

import torch

from mjepa.core import MJEPA
from mjepa.train import HORIZONS

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
OK = True


def check(name, cond, detail):
    global OK
    OK = OK and bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}: {detail}", flush=True)


def main():
    r_mem = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    n_write = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    torch.manual_seed(0)
    m = MJEPA(r_mem=r_mem, n_hor=len(HORIZONS)).to(DEV)
    dz, r = m.dz, m.r_mem
    print(f"记忆维度 r_mem={r_mem}，每条规则写 {n_write} 条；"
          f"可训练参数 {sum(p.numel() for p in m.parameters() if p.requires_grad):,}，"
          f"错题本 {m.Fmem.numel():,} 个运行态数字")

    obs, obs2 = torch.rand(8, 1, 64, 64, device=DEV), torch.rand(8, 1, 64, 64, device=DEV)
    act = torch.randint(0, 5, (8,), device=DEV)
    z0 = m.encode(obs)
    s0 = m.advance(z0, z0)
    loss = m.loss(s0, act, torch.zeros(8, dtype=torch.long, device=DEV),
                  m.target_encode(obs2), m.encode(obs2))
    loss.backward()
    check('梯度断路',
          m.Fmem.grad is None and all(p.grad is None for p in m.teacher_enc.parameters())
          and m.stem[0].weight.grad is not None and m.logit_a.grad is not None,
          f'错题本/慢老师 grad=None，眼睛与记忆滤波器有梯度，loss={float(loss):.4f}')
    m.zero_grad(set_to_none=True)

    def batch(n, seed, d, w, lo=0, hi=5):
        g = torch.Generator(device=DEV).manual_seed(seed)
        s = torch.randn(n, 2 * dz, device=DEV, generator=g)
        a = torch.randint(lo, hi, (n,), device=DEV, generator=g)
        k = m.key(s, a, torch.zeros(n, dtype=torch.long, device=DEV))
        return k, k @ m.S0.t() + torch.outer(m.mem_key(k) @ w, d)

    with torch.no_grad():
        d = torch.randn(dz, device=DEV)
        w = torch.randn(r, device=DEV)
        m.reset_memory()
        kv, zv = batch(256, 999, d, w)
        err0 = float((m.predict_from_key(kv) - zv).pow(2).mean())
        for i in range(n_write):
            m.write(*batch(1, 100 + i, d, w), lam=1.0)
        err1 = float((m.predict_from_key(kv) - zv).pow(2).mean())
        check('改规则写入', err1 < 0.1 * err0,
              f'{n_write} 条无标签经历后，没见过的新位置测试 MSE {err0:.5f} -> {err1:.5f}')

        m.reset_memory()
        dB = torch.randn(dz, device=DEV)
        wB = torch.randn(r, device=DEV)
        for i in range(n_write):
            m.write(*batch(1, 200 + i, d, w, 0, 2), lam=1.0)
        for i in range(n_write):
            m.write(*batch(1, 300 + i, dB, wB, 2, 5), lam=1.0)
        ka, za = batch(256, 998, d, w, 0, 2)
        kb, zb = batch(256, 997, dB, wB, 2, 5)
        ea = float((m.predict_from_key(ka) - za).pow(2).mean())
        eb = float((m.predict_from_key(kb) - zb).pow(2).mean())
        base_a = float((ka @ m.S0.t() - za).pow(2).mean())
        base_b = float((kb @ m.S0.t() - zb).pow(2).mean())
        check('两条规则共存', ea < base_a and eb < base_b,
              f'先写 A 再写 B：A {base_a:.5f} -> {ea:.5f}，B {base_b:.5f} -> {eb:.5f}')

        m.reset_memory()
        kx, zx = batch(n_write, 7, d, w)
        traj = []
        for _ in range(5):
            m.write(kx, zx, lam=1.0)
            traj.append(float((m.predict_from_key(kx) - zx).pow(2).mean()))
        check('写入收敛', traj[-1] < 0.2 * traj[0] and all(b <= a + 1e-12 for a, b in zip(traj, traj[1:])),
              f'同一批重复写 5 次，训练 MSE 轨迹 {[round(t, 6) for t in traj]}')

        m.reset_memory()
        s = torch.randn(4, 2 * dz, device=DEV)
        acts = torch.randint(0, 5, (4, 10), device=DEV)
        before = (m.Fmem.clone(), m.Hk.clone(), m.bz.clone())
        out = m.rollout(s, acts)
        same = all(torch.equal(b, a) for b, a in zip(before, (m.Fmem, m.Hk, m.bz)))
        check('做梦不写记忆', same and tuple(out.shape) == (4, 10, dz),
              f'闭眼推演 10 步，错题本与统计量一个数都没变，输出 {tuple(out.shape)}')

        m.memory_on = False
        zz = torch.randn(4, dz, device=DEV)
        out = m.advance(torch.randn(4, dz, device=DEV), zz)
        check('失忆对照', torch.equal(out[:, :dz], zz) and float(out[:, dz:].abs().max()) == 0.0,
              '关掉短期记忆后，记忆通道全为 0，状态只剩当前帧编码')

    print('全部通过' if OK else '有体检没过')
    return 0 if OK else 1


if __name__ == '__main__':
    sys.exit(main())
