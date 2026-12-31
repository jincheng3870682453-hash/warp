"""Classical causal controls, each tuned by validation prediction error only."""
import torch
from .model import roll,turn,polar,product,inv,forecast,lag,H,future

GRID={'threshold':[.18,.3,.42,.55,.7,.9,1.2],
      'ema':[.10,.20,.30,.45,.65,.8,.95],
      'curve':[3,4,5,6,7,8,10,12],
      'robust':[.15,.22,.30,.4,.5,.65,.8]}


def fit_curve(x,n):
    # Least-squares local circular path with estimated frequency, free offset and complex amplitude.
    v=x-lag(x,1)
    phi=roll(turn(v),n-2).mean(2)
    ts=torch.arange(1-n,H+1,device=x.device)
    k=polar(phi[...,None]*ts)
    a=roll(x,n)
    aa=a.mean(2,keepdim=True)
    b=k[:,:,:n]
    b0=b.mean(2,keepdim=True)
    r=b-b0
    beta=product(a-aa,inv(r)).sum(2,keepdim=True)/r.square().sum((2,3))[:,:,None,None].clamp_min(.0001)
    return aa+product(beta,k[:,:,n:]-b0)


def robust(x,cut):
    """Classical two-model switch using persistent discrepancies and previous turn."""
    v=x-lag(x,1)
    a=turn(v)
    smooth=roll(a,6).median(2).values
    old=lag(smooth,2)
    prev=lag(a,1)
    consistent=(a-prev).abs()<=cut
    new=((a+prev)*.5-old).abs()>cut
    mu=torch.where(consistent&new,(a+prev)*.5,smooth)
    return forecast(x,v,mu)


def classic(x,name,param):
    v=x-lag(x,1)
    a=turn(v)
    if name=='curve':
        return fit_curve(x,param)
    if name=='robust':
        return robust(x,param)
    if name=='threshold':
        hist=roll(a,6).mean(2)
        return forecast(x,v,torch.where((a-hist).abs()>param,a,hist))
    if name=='ema':
        rows=[a[:,0]]
        for p in a[:,1:].unbind(1):
            rows.append(rows[-1]*(1-param)+p*param)
        return forecast(x,v,torch.stack(rows,1))
    if name=='linear':
        return forecast(x,v,torch.zeros_like(a))
    if name=='frozen':
        return forecast(x,v,roll(a,5).mean(2))
    raise ValueError(name)


def select(x):
    y=future(x)[:,8:]
    out={}
    for name,grid in GRID.items():
        scores=[(classic(x,name,p)[:,8:-H]-y).square().mean().item() for p in grid]
        out[name]=dict(param=grid[scores.index(min(scores))],mse=scores)
    return out


def predict(x,settings):
    return {k:classic(x,k,v['param']) for k,v in settings.items()}|{k:classic(x,k,0) for k in ('linear','frozen')}
