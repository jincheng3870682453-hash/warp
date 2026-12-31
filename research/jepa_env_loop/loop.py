"""Causal three-frame features and delayed episode feedback for WideMJEPA's h8 head."""
from dataclasses import dataclass
from copy import deepcopy

import torch

H = 8
GRID = (.0001, .001, .01, .1)
CONTROLS = ('feedback', 'still', 'wrong_time')


@dataclass(frozen=True)
class Context:
    key: torch.Tensor
    now: torch.Tensor
    signature: torch.Tensor


def check_frames(x):
    if (x.ndim != 4 or x.shape[1:] != (1, 64, 64) or len(x) < 3 or
            not x.is_floating_point() or not x.isfinite().all() or x.min() < 0 or x.max() > 1):
        raise ValueError('expected [T,1,64,64] float in [0,1], T >= 3')


@torch.no_grad()
def contexts(w, prefix):
    """Row i uses only frames i,i+1,i+2. No batch statistics or temporal pooling."""
    check_frames(prefix)
    z = torch.cat([w.encode(chunk) for chunk in prefix.split(128)])
    a, b, c = z[:-2], z[1:-1], z[2:]
    h = torch.full((len(c),), 3, device=c.device, dtype=torch.long)
    def make(past):
        s = w.observe(past, 'signed')
        k = w.key(s, torch.zeros_like(h), h, past)
        return Context(k, c, z[:3].mean(0))
    return make((a, b, c)), make((c, c, c))


@torch.no_grad()
def reveal(w, frames):
    """A distinct phase, invoked only once forecasts for the entire episode are fixed."""
    check_frames(frames)
    if len(frames) < H + 3:
        raise ValueError('no matured prediction')
    target = torch.cat([w.target_encode(chunk) for chunk in frames[2:].split(128)])
    return target[:-H], target[H:]


def predict(ctx, head):
    # Supports a single [dz,dk] or a grid [J,dz,dk] of h8 matrices.
    return ctx.now + ctx.key @ head.transpose(-1, -2)


def mse(pred, actual):
    return (pred - actual).double().square().mean(dim=(-1, -2))


def install(base, head):
    """New independent model, same architecture, no new inference branch."""
    if head.shape != base.S0[3].shape or not head.isfinite().all():
        raise ValueError('invalid h8 head')
    out = deepcopy(base)
    with torch.no_grad():
        out.S0[3].copy_(head)
    return out


def _design(ctx):
    # Invertible change of basis for ridge; no physical labels or future context.
    d = ctx.now.shape[1]
    a,b,c = ctx.key[:, :3*d].double().chunk(3, dim=1)
    return torch.cat([4*(b-a), 4*(c-b), c, ctx.key[:,3*d:].double()], dim=1)


def _restore(beta, d):
    # [4(b-a),4(c-b),c,phi] @ beta == [a,b,c,phi] @ restored.T
    u,v,q = beta[:,:3*d].chunk(3, dim=1)
    return torch.cat([-4*u,4*(u-v),4*v+q,beta[:,3*d:]],dim=1).transpose(1,2).contiguous()


class Learner:
    """Online ridge on accumulated moments. Update once per completed episode.

    The ridge penalty is selected from *previously scored* forecasts, never test labels.
    The same regularization procedure is used in both negative controls.
    """
    def __init__(self, base_head, mode='feedback'):
        if mode not in CONTROLS:
            raise ValueError(mode)
        self.mode = mode
        self.d, k = base_head.shape
        self.choices = base_head.detach().clone()[None].expand(len(GRID),-1,-1)
        self.losses = base_head.new_zeros(len(GRID), dtype=torch.float64)
        self.xtx = self.losses.new_zeros((k,k))
        self.xty = self.losses.new_zeros((k,self.d))
        self.sumx = self.losses.new_zeros(k)
        self.n, self.rounds, self.selected = 0,0,1
        self.pending = None

    @property
    def head(self):
        return self.choices[self.selected]

    @torch.no_grad()
    def forecast(self, inputs):
        if self.pending is not None:
            raise RuntimeError('outstanding episode')
        ctx = inputs[1 if self.mode == 'still' else 0]
        trial = predict(ctx, self.choices)
        self.pending = (ctx,trial)
        return trial[self.selected].clone()

    @torch.no_grad()
    def complete(self, now_target, future):
        if self.pending is None:
            raise RuntimeError('forecast before feedback')
        ctx, trial = self.pending
        if (future.shape != ctx.now.shape or now_target.shape != future.shape or
                not future.isfinite().all() or not now_target.isfinite().all()):
            raise ValueError('feedback shape or finiteness mismatch')
        y = future
        if self.mode == 'wrong_time':
            # Preserve current-frame teacher calibration; misalign only the future change.
            y = now_target + (future-now_target).roll(len(future)//2, 0)
        if self.rounds:
            self.losses.add_(mse(trial, y))
            self.selected = int(self.losses.argmin().item())
        x = _design(ctx)
        self.xtx.addmm_(x.T,x)
        self.xty.addmm_(x.T,(y-ctx.now).double())
        self.sumx.add_(x.sum(0))
        self.n += len(x)
        self.rounds += 1
        trace = (self.xtx.trace() - self.sumx.square().sum()/self.n).clamp_min(1e-8)
        regs = self.losses.new_tensor(GRID) * trace + 1e-9
        gram = self.xtx.expand(len(GRID),-1,-1).clone()
        gram.diagonal(dim1=1,dim2=2).add_(regs[:,None])
        coef = torch.cholesky_solve(self.xty.expand(len(GRID),-1,-1),torch.linalg.cholesky(gram))
        self.choices = _restore(coef,self.d).to(ctx.key.dtype)
        if not self.choices.isfinite().all():
            raise ArithmeticError('bad fit')
        self.pending = None


def route(signature, centroids):
    """Choose one already-trained head from the first three observations only."""
    return int((centroids-signature[None]).square().mean(1).argmin().item())
