"""Common-shock simulator: pure observations can be identical despite different causes."""
from dataclasses import dataclass
import numpy as np
import torch

T=46
ARMS=('A','B','C','D','E','F')
# A stable. B one bad reading. C one torque impulse. D new field.
# E field as D then initial field. F field as D then another unseen field.


@dataclass
class Bundle:
    visible: np.ndarray  # [arms,base,T,2], input to rasterizer; NOT a predictor input
    true: np.ndarray
    j: np.ndarray
    k: np.ndarray
    theta: np.ndarray
    style: np.ndarray
    speed: np.ndarray

    def subset(self,start,stop):
        return Bundle(self.visible[:,start:stop],self.true[:,start:stop],
                      *(v[start:stop] for v in [self.j,self.k,self.theta,self.style,self.speed]))


def vec(x):
    return np.stack((x.real,x.imag),axis=-1).astype('f')


def make(seed,n,shift=False,train=False,same_after=False):
    """Angles are sampled per base. Conditional on the middle field, old/new are exchangeable."""
    rng=np.random.default_rng(seed)
    def sample():
        mag=rng.uniform(.59,.99,n)
        if shift:
            mag=np.where(rng.random(n)<.5,rng.uniform(.49,.58,n),rng.uniform(1.0,1.10,n))
        return mag*rng.choice([-1.,1.],size=n)
    mid=sample()
    def separated():
        x=sample()
        for _ in range(60):
            mask=np.abs(x-mid)<.35
            if not mask.any():
                break
            x=np.where(mask,sample(),x)
        assert np.all(np.abs(x-mid)>=.35)
        return x
    old,new=separated(),separated()
    j=rng.integers(10,16,n)
    k=j+rng.integers(12,18,n)
    center=32+32j+rng.uniform(-2,2,n)+1j*rng.uniform(-2,2,n)
    speed=rng.uniform(1.28,1.65,n) if shift else rng.uniform(1.7,2.2,n)
    phase=rng.uniform(-np.pi,np.pi,n)
    sigma=rng.uniform(.07,.17,n) if not shift else rng.uniform(.12,.21,n)
    jit=sigma[:,None]*(rng.normal(size=(n,T))+1j*rng.normal(size=(n,T)))
    tt=np.arange(T)[None]
    noise=rng.normal(0,.009 if shift else .002,(n,T))
    old_a=old[:,None]+noise
    # All arms have identical histories up to j-1; the B corrupted observation is made last.
    truth=[]
    for name in ARMS:
        a=old_a
        if name=='C':
            a=np.where(tt==j[:,None],mid[:,None]+noise,a)
        if name in 'DEF':
            later={'D':mid,'E':old,'F':new}[name]
            a=np.where(tt<j[:,None],old[:,None],np.where(tt<k[:,None],mid[:,None],later[:,None]))+noise
        vel=speed[:,None]*np.exp(1j*(phase[:,None]+a.cumsum(1)))
        pos=vel.cumsum(1)
        pos+=center[:,None]-pos[np.arange(n),j-1,None]
        truth.append(pos)
    truth=np.stack(truth)
    obs=truth+jit[None]
    idx=np.arange(n)
    obs[1,idx,j]=obs[2,idx,j]
    # Controls for the non-identifiability test: noiseless counterfeit camera track.
    if same_after:
        obs[1]=obs[3]
    assert np.array_equal(obs[1,idx,j],obs[3,idx,j])
    assert np.array_equal(obs[2,idx,j],obs[3,idx,j])
    assert np.array_equal(obs[3,idx,k-1],obs[4,idx,k-1])
    style=np.stack([rng.uniform(2.25,2.6,n) if shift else rng.uniform(2.85,3.15,n),
                    rng.uniform(.67,.82,n) if shift else rng.uniform(.84,1.,n)],1).astype('f')
    if train:
        # One row per independent history. No model sees an arm identifier or switch clock.
        arm=rng.integers(len(ARMS),size=n)
        obs=obs[arm,idx][None]
        truth=truth[arm,idx][None]
    visible=vec(obs)
    assert 4<=visible.min() and visible.max()<=59, (visible.min(),visible.max())
    return Bundle(visible,vec(truth),j,k,np.stack([old,mid,new],1),style,speed)


def render(points,style):
    """Same antialiased disk convention as mjepa.world.World._draw, variable size and contrast."""
    grid=torch.arange(64,device=points.device,dtype=torch.float32)
    xy=(points[:,:,None]-grid).square()
    d=(xy[:,1,:,None]+xy[:,0,None,:]).sqrt()
    return ((style[:,0,None,None]+.5-d).clamp(0,1)*style[:,1,None,None])[:,None]


def assert_histories(bundle):
    obs=bundle.visible
    assert len(obs)==6
    t=np.arange(T)
    for a in range(1,6):
        assert np.array_equal(obs[a][t<bundle.j[:,None]],obs[0][t<bundle.j[:,None]])
    for a in (1,2,4,5):
        assert np.array_equal(obs[a][t<=bundle.j[:,None]],obs[3][t<=bundle.j[:,None]])
    for a in (4,5):
        assert np.array_equal(obs[a][t<bundle.k[:,None]],obs[3][t<bundle.k[:,None]])
    # Check pixel bytes on the shared shock; B is a measurement fault, C and D are real.
    idx=np.arange(len(bundle.j))
    imgs=[render(torch.from_numpy(obs[a,idx,bundle.j]),torch.from_numpy(bundle.style)) for a in (1,2,3)]
    assert torch.equal(imgs[0],imgs[1]) and torch.equal(imgs[1],imgs[2])
    assert (np.linalg.norm(bundle.true[1,idx,bundle.j]-bundle.true[2,idx,bundle.j],axis=-1)>.2).all()
    return len(idx)
