"""Opt-in temporal adapter for a frozen WideMJEPA. No target, labels or pair index at inference."""
from typing import NamedTuple
import torch
from torch import nn


class State(NamedTuple):
    z: torch.Tensor                 # centered observed or forecast frame
    memory: torch.Tensor            # filtered temporal innovation


class Bridge(nn.Module):
    """Observation and silent transitions share one 2*d state. No frame queue."""
    def __init__(self,d=128):
        super().__init__()
        self.retention=nn.Parameter(torch.full((d,),1.65))
        self.project=nn.Parameter(torch.eye(d)*.28)
        self.transition=nn.Parameter(torch.eye(d)*.96)
        self.centering=nn.Parameter(torch.zeros(d,d))
        self.register_buffer('origin',torch.zeros(d))
        self.register_buffer('target_origin',torch.zeros(d))
        self.register_buffer('to_target',torch.eye(d))

    def start(self,code):
        return State(code-self.origin,torch.zeros_like(code))

    def see(self,s,code):
        z=code-self.origin
        return State(z,s.memory*self.retention.sigmoid()+(z-s.z))

    def tick(self,s):
        # One common autonomous transition. No elapsed-time or horizon input.
        return State(s.z+s.memory@self.project+s.z@self.centering,
                     s.memory@self.transition)

    def read(self,s):
        return s.z@self.to_target+self.target_origin

    def observe(self,history):
        if history.ndim!=3 or not history.size(1):
            raise ValueError('expected nonempty [batch,time,d]')
        s=self.start(history[:,0])
        for code in history[:,1:].unbind(1):
            s=self.see(s,code)
        return s

    def run(self,s,n):
        if not isinstance(n,int) or n<0:
            raise ValueError(n)
        for _ in range(n):
            s=self.tick(s)
        return s

    def forward(self,history,steps):
        s=self.observe(history)
        results=[]
        for _ in range(steps):
            s=self.tick(s)
            results.append(self.read(s))
        return torch.stack(results,1)


def clear(s):
    return State(s.z,torch.zeros_like(s.memory))


def ridge(x,y):
    x,y=x.double(),y.double()
    a,b=x.mean(0),y.mean(0)
    x=x-a
    w=torch.linalg.solve(x.T@x+.01*torch.eye(x.shape[-1],device=x.device,dtype=x.dtype),
                         x.T@(y-b))
    return a,b,w


class Stream:
    """Single-stream or fixed batch interface. None means one unobserved tick."""
    def __init__(self,model,bridge):
        self.model=model
        self.bridge=bridge
        self.state=None

    def reset(self):
        self.state=None

    @torch.no_grad()
    def push(self,image):
        if image is None:
            if self.state is None:
                raise ValueError('need an initial image')
            self.state=self.bridge.tick(self.state)
        else:
            if image.ndim!=4 or image.shape[1:]!=(1,64,64):
                raise ValueError('expected [batch,1,64,64]')
            if self.state is not None and image.size(0)!=len(self.state.z):
                raise ValueError('batch size changed without reset')
            z=self.model.encode(image)
            self.state=self.bridge.start(z) if self.state is None else self.bridge.see(self.state,z)
        return self.bridge.read(self.state)

    @torch.no_grad()
    def predict(self,steps=1):
        if self.state is None:
            raise ValueError('empty state')
        return self.bridge.read(self.bridge.run(self.state,steps))
