"""单帧稳健拟合去除 8x8 双线性纹理背景。python -m mjepa.bgfit"""
import torch

from mjepa.innovation import load
from mjepa.refit import SOURCE
from mjepa.train import DEV
from mjepa.transfer import center
from mjepa.world import World


def basis(shift=0.):
    """与 World._wmat 同一套双线性权重，展开成 4096x64 的系数基。"""
    pix = torch.arange(64, dtype=torch.float32, device=DEV)
    u = (pix + shift) / 8.0 - 0.5
    i0 = u.floor().clamp(0, 7).long()
    i1 = (i0 + 1).clamp(0, 7)
    w = (u - i0).clamp(0, 1)
    W = torch.zeros(64, 8, device=DEV)
    W[torch.arange(64, device=DEV), i0] += 1 - w
    W[torch.arange(64, device=DEV), i1] += w
    return torch.einsum('ia,jb->ijab', W, W).reshape(4096, 64)


@torch.no_grad()
def suppress(x, shift=0., iters=3, tau=.06, chunk=512):
    """x: [N,1,64,64]。从暗像素起步，迭代剔除亮于拟合值的像素（小球），只保留纹理。"""
    if len(x) > chunk:  # 中间张量是 [N,4096,64]，必须分块否则撑爆显存
        return torch.cat([suppress(x[i:i + chunk], shift, iters, tau, chunk)
                          for i in range(0, len(x), chunk)])
    A = basis(shift)
    flat = x.flatten(1).to(DEV)
    keep = (flat < tau).float()  # 起步就排除亮球，避免纹理系数吸收球的光
    if keep.sum() < 64 * len(flat):
        keep = torch.ones_like(flat)
    eye = torch.eye(64, device=DEV)
    fit = torch.zeros_like(flat)
    for _ in range(iters):
        Aw = A[None] * keep[:, :, None]
        C = torch.linalg.solve(Aw.transpose(1, 2) @ A[None] + 1e-4 * eye, Aw.transpose(1, 2) @ flat[:, :, None])
        fit = (A[None] @ C).squeeze(-1)
        keep = ((flat - fit).abs() < tau).float()
    return (flat - fit).clamp(0, 1).view_as(x)


@torch.no_grad()
def static(bg, n, seed):
    w = World(seed=seed, vscale=1, bg_persist=bg, bg_fresh=0)
    raw, ys = [], []
    for _ in range(n // 256):
        w.reset(256)
        raw.append(w.render())
        ys.append(center(w))
    return torch.cat(raw).to(DEV), torch.cat(ys)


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
        raw_tr, y_tr = static(bg, 8192, 834400)
        raw_te, y_te = static(bg, 8192, 999111)
        zr = lambda a: m.target_encode(a)
        print(f'== bg={bg}', flush=True)
        print(f'   原始帧读出            {px(ridge(zr(raw_tr), y_tr), zr(raw_te), y_te):.3f}', flush=True)
        for shift in (0., .125, .25, .375):
            s_tr, s_te = suppress(raw_tr, shift), suppress(raw_te, shift)
            print(f'   稳健拟合去纹理 shift={shift:<5} {px(ridge(zr(s_tr), y_tr), zr(s_te), y_te):.3f}'
                  f'  残差均方 {float((raw_te - s_te).square().mean()):.5f}', flush=True)


if __name__ == '__main__':
    main()
