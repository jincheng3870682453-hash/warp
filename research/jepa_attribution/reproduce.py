"""Deterministic execution adapter for the pinned CUDA median call; no protocol edits."""
import inspect
import sys
import torch
from . import baselines as b, study as s, evaluate as ev
from .audit import HERE, sha
from .model import turn, roll, lag, forecast

original = b.robust


def robust(x,cut):
    """Classical two-model switch using persistent discrepancies and previous turn."""
    v=x-lag(x,1)
    a=turn(v)
    smooth=roll(a,6).sort(dim=2,stable=True).values[:,:,2]
    old=lag(smooth,2)
    prev=lag(a,1)
    consistent=(a-prev).abs()<=cut
    new=((a+prev)*.5-old).abs()>cut
    mu=torch.where(consistent&new,(a+prev)*.5,smooth)
    return forecast(x,v,mu)


def install():
    s.check()
    before = inspect.getsource(original)
    after = before.replace('median(2).values','sort(dim=2,stable=True).values[:,:,2]')
    assert after != before and after == inspect.getsource(robust)
    assert torch.are_deterministic_algorithms_enabled()
    gen = torch.Generator().manual_seed(221173)
    x = torch.randn(128, 46, 2, generator=gen)
    x[::3] = x[::3].round()
    w = roll(turn(x-lag(x,1)),6)
    for cut in b.GRID['robust']:
        assert torch.equal(original(x,cut), robust(x,cut))
    assert torch.equal(w.median(2).values, w.to(s.D).sort(dim=2,stable=True).values[:,:,2].cpu())
    b.robust = robust
    print('Median parity: CPU predictions at 7 cuts; 5888 windows on',s.D,
          'adapter',sha(HERE/'reproduce.py'),flush=True)


def main(job,*seeds):
    s.setup()
    install()
    if job=='check':
        return
    for i in (list(map(int,seeds)) if seeds else range(3)):
        if job=='train':
            s.train(i)
        elif job=='evaluate':
            for split in ('test','shift'):
                ev.run(i,split)
        else:
            raise ValueError(job)


if __name__=='__main__':
    main(*sys.argv[1:])
