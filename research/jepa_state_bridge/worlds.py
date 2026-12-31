"""Trajectory generator. All physics labels stay on the rendering/scoring side."""
from dataclasses import dataclass
import numpy as np
import torch
from mjepa.world import World, SHADE


@dataclass
class Scene:
    past: np.ndarray      # [B,steps,3,2]; only actually visible frames
    future: np.ndarray    # from the last available observation, not from t=0
    gap: int
    paired: bool
    width: int


def scenes(seed,n,kind,paired=True,width=3,steps=7):
    """Common moving carrier or unobserved coasting; A,B not ordered by speed."""
    rng=np.random.default_rng(seed)
    def draw(lo,hi,count):
        return rng.uniform(lo,hi,(count,1,3,2)).astype(np.float32)
    x=draw(22,42,n)
    u=draw(-.38,.38,n)
    if paired:
        x=np.concatenate([x,x])
        u=np.concatenate([u,u])
    v=draw(-1.35,1.35,len(x))
    k=np.arange(1,steps+1,dtype=np.float32)[None,:,None,None]
    if kind=='carry':
        # The discs travel on a moving carrier for 'width' ticks, then resume.
        # Their hidden relative velocities never enter the predictor.
        t=np.arange(-width-3,1,dtype=np.float32)[None,:,None,None]
        past=x+t*u+np.minimum(t+width-1,0)*v
        future=x+k*(u+v)
        gap=0
    elif kind in ('blind','reverse'):
        t=np.arange(-3,1,dtype=np.float32)[None,:,None,None]
        past=x+t*v
        future=x+k*(v if kind=='blind' else -v)
        gap=width
    else:
        raise ValueError(kind)
    for a in (past,future):
        if not (np.isfinite(a).all() and a.min()>=4 and a.max()<=59.5):
            raise ValueError('trajectory out of frame')
    return Scene(past,future,gap,paired,width)


def render(pos):
    w=World(seed=202611,bg_persist=0,bg_fresh=0,vscale=1).reset(len(pos))
    w.st[...,:2]=pos
    return w.render()


def xy(pos):
    return torch.from_numpy(np.average(pos,axis=-2,weights=SHADE)).double()


def check_pair(scene):
    """Check pixels, not just latent coordinates, in bounded batches."""
    n=len(scene.past)//2
    if not scene.paired or n==0:
        raise ValueError('paired only')
    count=0
    for i in range(0,n,128):
        ix=np.arange(i,min(i+128,n))
        indices=np.r_[ix,ix+n]
        def equal(pos):
            left,right=render(pos[indices]).chunk(2)
            return (left==right).flatten(1).all(1)
        assert not equal(scene.past[:,0]).any()
        assert equal(scene.past[:,-1]).all()
        if not scene.gap:
            for j in range(-scene.width,0):
                assert equal(scene.past[:,j]).all()
            a,b=[render(scene.past[ix,j]) for j in (-3,-1)]
            assert (a!=b).flatten(1).any(1).all()
            assert not equal(scene.past[:,-scene.width-1]).any()
        for step in (0,3,6):
            if step<scene.future.shape[1]:
                assert not equal(scene.future[:,step]).any()
        count+=len(ix)
    return count


@torch.no_grad()
def codes(m,pos,teacher=False):
    """Cache frozen frame encodings; each row and frame encoded independently."""
    dev=next(m.parameters()).device
    enc=m.target_encode if teacher else m.encode
    flat=pos.reshape(-1,3,2)
    parts=[enc(render(flat[i:i+512]).to(dev)) for i in range(0,len(flat),512)]
    return torch.cat(parts).view(*pos.shape[:-2],m.dz)

def paired_codes(m,pos,teacher=False):
    # Same kernel geometry on both halves. Avoid CPU SIMD tail roundoff as a cue.
    return torch.cat([codes(m,p,teacher) for p in np.split(pos,2)])
