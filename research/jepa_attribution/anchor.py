"""One optional persistent turn estimate. Never receives a switch time or clean target."""
import torch
from .model import polar, product, inv, roll, lag, H

WARM = 9


def estimate(x):
    # Profile out translation and complex amplitude on the first complete window.
    # Sum of unit velocities handles the straight-line limit as well as either turn sign.
    if x.shape[1] < WARM:
        raise ValueError('no complete window')
    angles = torch.linspace(-1.4,1.4,561,device=x.device)
    path = polar(angles[:,None]*torch.arange(WARM,device=x.device)).cumsum(1)
    path = path-path.mean(1,keepdim=True)
    path = path/path.square().sum((1,2),keepdim=True).sqrt()
    y = x[:,:WARM]-x[:,:WARM].mean(1,keepdim=True)
    corr = product(y[:,None], inv(path)[None]).sum(2)
    return angles[corr.square().sum(-1).argmax(1)]


def candidates(x,theta):
    # For each suffix L, fit center and velocity anew, keeping only the stored angle.
    # Test the fit on available observations, not their future.
    for n in range(3,WARM+1):
        k = polar(theta[:,None]*torch.arange(n+H,device=x.device)).cumsum(1)
        k = k-k[:,:n].mean(1,keepdim=True)
        v = k[:,:n]
        a = roll(x,n)
        y = a-a.mean(2,keepdim=True)
        beta = product(y,inv(v)[:,None]).sum(2)/v.square().sum((1,2))[:,None,None].clamp_min(1.e-5)
        fit = product(beta[:,:,None],k[:,None])
        sigma = ((y-fit[:,:,:n]).square().sum((2,3))/(2*n-4)).sqrt()
        pred = a.mean(2,keepdim=True)+fit[:,:,n:]
        yield sigma,pred


def retrieve(x,default,theta,cut,blend,steady,departure,disagreement):
    # More consistent and longer fits supersede shorter ones. Erasure returns default.
    if theta is None:
        return default
    out = default
    for sigma,p in candidates(x,theta):
        w = torch.sigmoid((1-sigma/cut)*8)
        out = torch.lerp(out,p,w[...,None,None])
    # The last sigma is for a nine-point window. Only boost a putative return
    # when the old rule had failed on an earlier, fully observed window.
    t = torch.arange(x.size(1),device=x.device)
    away = (lag(sigma,4)>departure)&(t>=WARM+3)
    cap = steady+(blend-steady)*away.float()
    risk = (out-default).square().mean((-1,-2))
    amount = cap/(1+risk/disagreement**2)
    p = torch.lerp(default,out,amount[...,None,None])
    return torch.where((t>=WARM-1)[None,:,None,None],p,default)


def predict(x,net,settings):
    default = net(x,'erased')
    if x.size(1)<WARM:
        return default
    return retrieve(x,default,estimate(x),**settings)


class Register:
    """Single-stream or batched streaming inference with one scalar per stream beyond the ring."""
    def __init__(self,net,settings):
        self.net,self.settings = net,settings
        self.x,self.theta = None,None

    def push(self,x):
        # The erased path depends on at most 13 codes, including the current code.
        self.x = x[:,None] if self.x is None else torch.cat((self.x,x[:,None]),1)[:,-13:]
        if self.theta is None and self.x.shape[1]==WARM:
            self.theta = estimate(self.x)
        p = self.net(self.x,'erased')
        return retrieve(self.x,p,self.theta,**self.settings)[:,-1]
