"""Unlabelled replay bank. Compute a WideMJEPA h8 head from previous episodes only."""
from dataclasses import dataclass
import numpy as np
import torch
from .loop import H, contexts, _design, _restore, predict, reveal, check_frames, install

K = 8
ALPHA = .001


@dataclass
class Episode:
    sig: torch.Tensor
    xtx: torch.Tensor
    xty: torch.Tensor
    sumx: torch.Tensor
    change: torch.Tensor
    cross: torch.Tensor
    power: torch.Tensor
    n: int


@torch.no_grad()
def prefix(w, frames):
    if len(frames)!=3:
        raise ValueError('only the first three frames may select the bank')
    check_frames(frames)
    return w.encode(frames).mean(0)


def neighbor_ids(entries,sig):
    if not entries:
        return []
    distances = (torch.stack([e.sig for e in entries])-sig).square().sum(1)
    return torch.argsort(distances,stable=True)[:K].tolist()


@torch.no_grad()
def record(ctx,sig,now,future):
    if not (now.shape==future.shape==ctx.now.shape):
        raise ValueError('unmatched feedback')
    if not (now.isfinite().all() and future.isfinite().all()):
        raise ValueError('non-finite feedback')
    x = _design(ctx)
    # The first two targets for velocity calibration are omitted (outside "now").
    d = (now[2:]-now[:-2]).double()
    diff = (future-now).double()
    return Episode(sig.clone(),x.T@x,x.T@(future-ctx.now).double(), x.sum(0),
                   diff.float(),(d*diff[2:]).sum(),d.square().sum(),len(x))


@torch.no_grad()
def solve(entries):
    if not entries:
        raise ValueError('empty memory')
    n=sum(e.n for e in entries)
    gram=sum(e.xtx for e in entries)
    rhs=sum(e.xty for e in entries)
    sx=sum(e.sumx for e in entries)
    scale=(gram.trace()-sx.square().sum()/n).clamp_min(1e-8)
    gram.diagonal().add_(scale*ALPHA+1e-9)
    coef=torch.cholesky_solve(rhs,torch.linalg.cholesky(gram))
    return _restore(coef[None],rhs.shape[1])[0].float()


def choose(w,entries,sig):
    ids = neighbor_ids(entries,sig)
    return (solve([entries[i] for i in ids]) if ids else None),ids


class LiveReplay:
    """Feed frames without task IDs. No teacher on imagined observations, no peeking.

    begin -> push each measured frame -> end. Learned heads last for one entire
    episode. A hold predictor is used on a cold start. Limit memory explicitly.
    """
    def __init__(self,w,capacity=24):
        if capacity<K:
            raise ValueError('capacity must be at least K')
        self.capacity = capacity
        self.w=w
        self.entries=[]
        self.active=False

    def begin(self,learn=True):
        if self.active:
            raise RuntimeError('finish the previous episode')
        self.frames=[]
        self.predictions=[]
        self.targets=[]
        self.recent=[]
        self.learn=learn
        self.head=None
        self.ids=[]
        self.sig=None
        self.active=True

    @torch.no_grad()
    def push(self,image):
        if not self.active:
            raise RuntimeError('call begin() first')
        if image.shape!=(1,64,64) or image.dtype!=torch.float32 or image.device!=self.w.S0.device:
            raise ValueError('one [1,64,64] float32 frame on model device required')
        if not image.isfinite().all() or image.min()<0 or image.max()>1:
            raise ValueError('invalid pixel value')
        image=image.detach().clone()
        self.frames.append(image)
        self.recent.append(self.w.encode(image[None]))
        self.recent=self.recent[-3:]
        true=self.w.target_encode(image[None])
        self.targets.append(true)
        t=len(self.frames)-1
        if t<2:
            return None
        if t==2:
            self.sig=prefix(self.w,torch.stack(self.frames))
            self.head,self.ids=choose(self.w,self.entries,self.sig)
            self.model=install(self.w,self.head) if self.head is not None else None
        y=true if self.model is None else self.model.predict_from_past(self.recent)[:,3]
        self.predictions.append(y)
        # The only new score at t belongs to the prediction made at t-8.
        err=None if t<2+H else (self.predictions[t-H-2]-true).double().square().mean()
        return {'time':t,'for_time':t+H,'forecast':y[0].clone(),'matured_mse':err}

    @torch.no_grad()
    def end(self):
        if not self.active:
            raise RuntimeError('episode is not open')
        self.active=False
        if len(self.frames)<H+3:
            raise ValueError('no matured predictions')
        y=torch.cat(self.predictions[:-H])
        all_z=torch.cat(self.targets)
        now,future=all_z[2:-H],all_z[H+2:]
        if self.learn:
            ctx,_=contexts(self.w,torch.stack(self.frames[:-H]))
            self.entries.append(record(ctx,self.sig,now,future))
            self.entries=self.entries[-self.capacity:]
        return {'windows':len(y),'entries':len(self.entries),'ids':self.ids.copy(),
                'mse':float((y-future).double().square().mean()),
                'hold':float((now-future).double().square().mean())}
