"""Frozen JEPA spatial moment readout learned from static images, without physical labels."""
import torch
from torch import nn
from mjepa.core import WideMJEPA
from .audit import SOURCES
from .worlds import render


def centroid(img):
    g=torch.arange(64,device=img.device,dtype=img.dtype)
    mass=img.sum((2,3)).clamp_min(1e-6)
    return torch.stack([(img[:,0].sum(dim=d)*g).sum(-1) for d in (1,2)],1)/mass


class Sensor(nn.Module):
    def __init__(self,i,device):
        super().__init__()
        self.m=WideMJEPA.load(SOURCES[2+i],device).eval().requires_grad_(False)
        self.register_buffer('empty',self.m.stem(torch.zeros(1,1,64,64,device=device)))
        self.register_buffer('read',torch.zeros(65,2,device=device))

    def features(self,image):
        # Remove the zero response, take per-channel first moments of the local activations.
        f=(self.m.stem(image)-self.empty).abs()
        g=torch.arange(16,device=f.device,dtype=f.dtype)*4+1.5-31.5
        mass=f.sum((2,3)).clamp_min(1.e-5)
        return torch.cat([*[(f.sum(dim=d)*g).sum(-1)/mass for d in (2,3)],
                          torch.ones_like(mass[:,:1])],1)

    def forward(self,x):
        return self.features(x)@self.read+31.5

    @torch.no_grad()
    def fit(self,n=8192):
        dev=self.read.device
        rng=torch.Generator(device='cpu').manual_seed(77671)
        rows=[]
        for _ in range(n//512):
            u=torch.rand(512,4,generator=rng).to(dev)
            img=render(u[:,:2]*48+8,torch.stack([2.85+.3*u[:,2],.84+.16*u[:,3]],1))
            rows.append((self.features(img),centroid(img)-31.5))
        x,y=[torch.cat(v).double() for v in zip(*rows)]
        self.read.copy_(torch.linalg.solve(x.T@x+.001*torch.eye(x.size(1),device=dev,dtype=x.dtype),x.T@y))
        return self

    @torch.no_grad()
    def stream(self,bundle,raw=False,full=False):
        pos=bundle.visible
        d=self.read.device
        sty=torch.as_tensor(bundle.style,device=d)
        x=torch.as_tensor(pos.reshape(-1,2),device=d)
        out=[]
        for start in range(0,len(x),512):
            part=x[start:start+512]
            idx=torch.arange(start,start+len(part),device=d)//pos.shape[-2]%len(sty)
            image=render(part,sty[idx])
            out.append(self.m.encode(image) if full else (centroid(image) if raw else self(image)))
        return torch.cat(out).view(*pos.shape[:-1],-1)
