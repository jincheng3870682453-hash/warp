"""python -m mjepa.forks_check：构造干预、打分、无泄露探针、差分状态的自检。"""
import numpy as np
import torch

from mjepa.core import MJEPA
from mjepa.forks import frames, metrics
from mjepa.innovation import predict, simulate
from mjepa.train import probe_r2
from mjepa.world import World


def main():
    torch.set_num_threads(2)
    torch.manual_seed(19)
    for task in ('velocity', 'acceleration'):
        world = World(mu=0, e=1, bg_persist=0, bg_fresh=0, vscale=1, seed=41)
        a, b, now, y = list(frames(world, 32, (-2, -1, 0, 4), task, paired=True))
        assert torch.equal(now[:32], now[32:]) and not torch.equal(a[:32], a[32:])
        assert torch.equal(b[:32], b[32:]) == (task == 'acceleration')
        assert not torch.equal(y[:32], y[32:])
        if task == 'velocity':
            # 解析直线和原引擎四个子步的轨迹一致（取整附近允许浮点误差）。
            replay = World(mu=0, e=1, bg_persist=0, bg_fresh=0, vscale=1, seed=41)
            replay.reset(64)
            replay.st[..., :2] = replay.rng.uniform(14, 50, (64, 3, 2))
            replay.st[32:, :, :2] = replay.st[:32, :, :2]
            replay.st[..., 2:] = replay.st[..., 2:].clip(-2, 2)
            assert torch.equal(now, replay.render())
            for _ in range(4):
                check = replay.step(np.zeros(64, dtype='int64'))
            assert torch.allclose(check, y, atol=1e-4)
    y = torch.randn(2, 64, 10)
    perfect = metrics(y, y)
    assert perfect['match'] == perfect['choice'] == perfect['delta_skill'] == 1
    assert metrics(y.flip(0), y)['choice'] == 0
    same = metrics(y[0:1].expand_as(y), y)
    assert same['match'] == same['choice'] == .5 and same['delta_skill'] == 0
    m = MJEPA(n_hor=4)
    z = torch.randn(16, m.dz)
    for mode in ('delta', 'signed'):
        assert m.observe([z, z, z], mode)[:, m.dz:].count_nonzero() == 0
    past = [torch.randn_like(z), torch.randn_like(z), z]
    hi = torch.arange(4).expand(16, -1)
    pred = predict(m, past, hi, 'delta', True)
    assert pred.shape == (16, 4, m.dz)
    assert torch.allclose(pred[:, 2], predict(m, past, hi[:, 2], 'delta', True), atol=2e-6)
    pred.square().mean().backward()
    assert m.Bmem.weight.grad.norm() > 0 and m.logit_a.grad.norm() > 0
    m.zero_grad(set_to_none=True)
    locked = simulate(m, past, 'signed', 'locked', 3)
    feedback = simulate(m, past, 'signed', 'feedback', 3)
    assert torch.equal(locked[0], feedback[0]) and not torch.equal(locked[1], feedback[1])
    locked[-1].square().mean().backward()
    assert m.logit_a.grad.norm() > 0
    m.memory_on = False
    assert torch.equal(m.observe(past, 'signed'), m.observe([z, z, z], 'signed'))
    x = torch.randn(256, 8)
    y = x[:, :2] * 3
    assert probe_r2(x, y) > .99 and probe_r2(x.repeat(1, 24), y) > .99
    y[192:] *= -1
    assert probe_r2(x, y) < 0  # 不用测试集重新挑大正则去掩饰反向预测
    print('PASS: fork isolation, world agreement, scoring, state, gradient and probe split')


if __name__ == '__main__':
    main()
