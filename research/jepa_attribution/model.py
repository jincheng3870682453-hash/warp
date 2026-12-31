"""Causal two-level forecaster. Only observed image codes enter, never targets or events."""
import torch
from torch import nn
from torch.nn import functional as F

H=3
WINDOW=8
HISTORY=36
WIDTH=64


def lag(x,n):
    return torch.cat([x[:,:1].expand(-1,n,*x.shape[2:]),x],dim=1)[:,:x.shape[1]]


def roll(x,k):
    return torch.cat([x[:,:1].expand(-1,k-1,*x.shape[2:]),x],dim=1).unfold(1,k,1).movedim(-1,2)


def product(a,b):
    return torch.stack([a[...,0]*b[...,0]-a[...,1]*b[...,1],
                        a[...,0]*b[...,1]+a[...,1]*b[...,0]],-1)


def unit(v):
    return v/torch.linalg.vector_norm(v,dim=-1,keepdim=True).clamp_min(1.e-5)


def inv(x):
    return torch.stack([x[...,0],-x[...,1]],-1)


def polar(a):
    return torch.stack([torch.cos(a),torch.sin(a)],-1)


def turn(v):
    pair=product(inv(lag(v,1)),v)
    return torch.atan2(pair[...,1],pair[...,0])


def forecast(x,v,a):
    """Constant local turn prior. Both classical and learned forecasters see the same codes."""
    h=torch.arange(1,H+1,device=x.device)
    return x[:,:,None]+product(v[:,:,None],polar(a[...,None]*h)).cumsum(2)


def encode(x):
    v=x-lag(x,1)
    a=turn(v)
    direction=unit(v)
    # A unit vector is required even after a perfectly stationary frame.
    direction=torch.where((v.square().sum(-1,keepdim=True)<1e-9),x.new_tensor([1.,0.]),direction)
    d=direction[:,:,None]
    axis=inv(d)
    seq=roll(v,WINDOW)
    speeds=seq.norm(dim=-1)
    scale=speeds.mean(2,keepdim=True).clamp(.8,3.)
    history=product(seq,axis)/scale[...,None]
    base=forecast(x,v,roll(a,5).mean(2))
    # Reveal a residual only once its target observation has arrived.
    recent=[]
    for k in range(1,H+1):
        error=x-lag(base[:,:,k-1],k)
        recent.append((product(roll(error,4),axis)/scale[...,None]).clamp(-6,6))
    errors=torch.cat(recent,2)
    # Old motion dictionary: select the lowest-dispersion six-transition episode
    # ending 9..27 steps before the present. No learned identities or segment boundaries.
    windows=roll(a,6)
    means=windows.mean(2)
    var=(windows-means[...,None]).square().mean(2)
    candidates=roll(lag(means,9),19)
    risk=roll(lag(var,9),19)
    age=torch.arange(x.shape[1],device=x.device)[:,None]-torch.arange(27,8,-1,device=x.device)
    valid=age>=7
    risk=torch.where(valid,risk,torch.full_like(risk,1.e6))
    ix=risk.argmin(2,keepdim=True)
    mu=candidates.gather(2,ix)
    uncertainty=risk.gather(2,ix).sqrt()
    available=(uncertainty<.40).to(x.dtype)
    memory=torch.cat([mu*available,uncertainty*available,available],-1)
    z=torch.cat([history.flatten(2),scale-1.7,errors.flatten(2),memory],-1)
    return z,base,d,scale[...,None]


def memory_action(z,mode):
    if mode=='enabled':
        return z
    if mode=='erased':
        return torch.cat([z[...,:-3],z[...,-3:]*0],-1)
    if mode=='alien':
        return torch.cat([z[...,:-3],z[...,-3:].roll(1,0)],-1)
    raise ValueError(mode)


DIM=WINDOW*2+1+4*H*2+3


class ErrorNet(nn.Module):
    """Predict the next signed residuals, with an independently ablatable old dictionary."""
    def __init__(self,plain=False):
        super().__init__()
        self.plain=plain
        self.net=nn.Sequential(nn.Linear(DIM,WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH),
                          nn.SiLU(),nn.Linear(WIDTH,WIDTH),nn.SiLU(),nn.Linear(WIDTH,2*H))

    def local(self,z):
        if self.plain:
            # Same number of weights and matmuls, no delayed errors or episodic dictionary.
            # Deterministic quadratic lift of the same recent velocity window.
            u=z[...,:2*WINDOW+1]
            z=torch.cat([u,u.square(),u[...,:10].sin()],-1)
        return self.net(z).reshape(*z.shape[:-1],H,2)

    def forward(self,x,mode='enabled'):
        z,base,d,scale=encode(x)
        return base+product(self.local(memory_action(z,mode))*scale,d)


def future(x):
    return torch.stack([x[:,h:x.shape[1]-H+h] for h in range(1,H+1)],2)


def examples(x):
    z,base,d,scale=encode(x)
    # No simulator state or hidden clean target participates in training.
    y=product(future(x)-base[:,:-H],inv(d[:,:-H]))/scale[:,:-H]
    return z[:,8:-H].flatten(0,1),y[:,8:].flatten(0,1)


class Online:
    """Recent codes and old memory are derived causally; fixed per-stream space."""
    def __init__(self,net):
        self.net=net
        self.codes=None

    def push(self,x,mode='enabled'):
        if x.ndim!=2 or x.shape[-1]!=2:
            raise ValueError('one [B,2] frame at a time')
        if self.codes is not None and self.codes.shape[0]!=len(x):
            raise ValueError('batch size changed without reset')
        self.codes=x[:,None] if self.codes is None else torch.cat([self.codes,x[:,None]],1)[:,-HISTORY:]
        return self.net(self.codes,mode)[:,-1]

    def reset(self):
        self.codes=None
