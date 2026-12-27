"""背景读出上限：加大数据量、标准化、正则扫描和更大 MLP，看位置到底在不在表示里。python -m mjepa.bgreadout"""
import torch
from torch import nn

from mjepa.innovation import load
from mjepa.refit import SOURCE
from mjepa.train import DEV
from mjepa.transfer import center
from mjepa.world import World


@torch.no_grad()
def static(m, bg, n, seed):
    w = World(seed=seed, vscale=1, bg_persist=bg, bg_fresh=0)
    z, xy = [], []
    for _ in range(n // 256):
        w.reset(256)
        z.append(m.target_encode(w.render().to(DEV)))
        xy.append(center(w))
    return torch.cat(z), torch.cat(xy)


def px(reader, z, y):
    return float((reader(z) - y).square().mean().sqrt())


def ridge_raw(x, y):
    x, y = x.double(), y.double()
    mx, my = x.mean(0), y.mean(0)
    x = x - mx
    w = torch.linalg.solve(x.T @ x + .01 * torch.eye(x.shape[1], device=DEV, dtype=x.dtype), x.T @ (y - my))
    return lambda a: ((a.double() - mx) @ w + my).float()


def ridge_std(x, y, val, regs=(.1, 1., 10., 100., 1000., 10000.)):
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-3)
    f = lambda a: (a - mu) / sd
    fx, fv = f(x).double(), f(val[0]).double()
    yy, yv = y.double(), val[1].double()
    my = yy.mean(0)
    best = (float('inf'), None)
    for reg in regs:
        w = torch.linalg.solve(fx.T @ fx + reg * torch.eye(fx.shape[1], device=DEV, dtype=fx.dtype), fx.T @ (yy - my))
        err = float(((fv @ w + my) - yv).square().mean())
        if err < best[0]:
            best = (err, w)
    return lambda a: ((f(a).double() @ best[1] + my)).float()


def mlp(x, y, hidden=256, steps=3000):
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-3)
    torch.manual_seed(11)
    net = nn.Sequential(nn.Linear(x.shape[1], hidden), nn.SiLU(), nn.Linear(hidden, 2)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    for _ in range(steps):
        ix = torch.randint(len(x), (256,), device=DEV)
        loss = (net((x[ix] - mu) / sd) - (y[ix] - 32) / 10).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    return lambda a: net((a - mu) / sd) * 10 + 32


def main():
    torch.set_num_threads(2)
    m = load(SOURCE / 'signed_s0.pt')[0]
    m.requires_grad_(False)
    for bg in (0., .15):
        x, y = static(m, bg, 32768, 834400)
        v = static(m, bg, 4096, 777001)
        t = static(m, bg, 8192, 999111)
        print(f'== bg={bg}  训练 {len(x)} 张  测试 {len(t[0])} 张', flush=True)
        print(f'   原始岭回归(8192,reg=.01)  {px(ridge_raw(*static(m, bg, 8192, 834400)), *t):.3f}', flush=True)
        print(f'   原始岭回归(32768,reg=.01) {px(ridge_raw(x, y), *t):.3f}', flush=True)
        print(f'   标准化岭回归+正则扫描     {px(ridge_std(x, y, v), *t):.3f}', flush=True)
        print(f'   MLP 128-256-2 (32768)     {px(mlp(x, y), *t):.3f}', flush=True)


if __name__ == '__main__':
    main()
