"""像素级背景抑制能否恢复位置读出：冻结编码器，只改输入。python -m mjepa.bgsuppress"""
import torch

from mjepa.innovation import load
from mjepa.refit import SOURCE
from mjepa.train import DEV
from mjepa.transfer import center
from mjepa.world import World


@torch.no_grad()
def frames_with_bg(bg, n, seed, hist=3):
    """返回 (原始当前帧, 中值背景抑制后的当前帧, 重心)。"""
    w = World(seed=seed, vscale=1, bg_persist=bg, bg_fresh=0)
    zero = torch.zeros(256, dtype=torch.long)
    raw, sup, ys = [], [], []
    for _ in range(n // 256):
        w.reset(256)
        stack = [w.render()]
        for _ in range(hist - 1):
            stack.append(w.step(zero))
        stack = torch.stack(stack, 0)
        base = stack.median(0).values
        raw.append(stack[-1])
        sup.append((stack[-1] - base).clamp(0, 1))
        ys.append(center(w))
    return torch.cat(raw), torch.cat(sup), torch.cat(ys)


def ridge(x, y):
    x, y = x.double(), y.double()
    mx, my = x.mean(0), y.mean(0)
    x = x - mx
    w = torch.linalg.solve(x.T @ x + .01 * torch.eye(x.shape[1], device=DEV, dtype=x.dtype), x.T @ (y - my))
    return lambda a: ((a.double() - mx) @ w + my).float()


def px(reader, z, y):
    return float((reader(z) - y).square().mean().sqrt())


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m = load(SOURCE / 'signed_s0.pt')[0]
    m.requires_grad_(False)
    for bg in (0., .15):
        print(f'== bg={bg}', flush=True)
        raw_tr, _, y_tr = frames_with_bg(bg, 8192, 834400)
        raw_te, _, y_te = frames_with_bg(bg, 8192, 999111)
        zr_tr, zr_te = m.target_encode(raw_tr.to(DEV)), m.target_encode(raw_te.to(DEV))
        print(f'   原始帧读出        {px(ridge(zr_tr, y_tr), zr_te, y_te):.3f}', flush=True)
        for hist in (3, 8, 16, 32):
            sup_tr = frames_with_bg(bg, 8192, 834400, hist)[1]
            sup_te = frames_with_bg(bg, 8192, 999111, hist)[1]
            zs_tr, zs_te = m.target_encode(sup_tr.to(DEV)), m.target_encode(sup_te.to(DEV))
            print(f'   中值背景抑制 h={hist:2d}  {px(ridge(zs_tr, y_tr), zs_te, y_te):.3f}', flush=True)


if __name__ == '__main__':
    main()
