"""Frame-at-a-time version of the two-slot experiment. No event time or world metadata."""
import torch
from . import challenge as c
from .anchor import WARM,retrieve
from .trial import CFG
from .study import load
from .worlds import make,render


class Stream:
    """Batch identities must not change within a stream. Reset only between independent runs."""
    def __init__(self,sensor,net):
        self.sensor,self.net = sensor,net
        self.reset()

    def reset(self):
        self.x = self.last = self.state = None

    @torch.no_grad()
    def push(self,frame):
        if frame.ndim!=4 or frame.shape[1:]!=(1,64,64):
            raise ValueError('expected float [B,1,64,64] grayscale images')
        return self.code(self.sensor(frame))

    @torch.no_grad()
    def code(self,z):
        if z.ndim!=2 or z.shape[-1]!=2:
            raise ValueError('one two-dimensional code per stream')
        if self.x is None:
            self.x = z[:,None]
            self.state = z.new_zeros((len(z),5))
            self.last = z.new_zeros(len(z)),z.new_zeros(len(z),dtype=torch.bool)
        else:
            if len(z)!=len(self.x):
                raise ValueError('changed batch; reset first')
            self.x = torch.cat((self.x,z[:,None]),1)[:,-13:]
        hist = self.x[:,-WARM:]
        q,ok = c.angles(hist)
        current,valid = q[:,-1],ok[:,-1]
        theta = (current+self.last[0])/2
        confirmed = valid & self.last[1] & ((theta-current).abs()<=.03)
        self.last = current,valid
        old,occupied,active,ready,_ = self.state.unbind(1)
        delta = (theta-active).abs()
        change = confirmed & ready.bool() & (delta>.18)
        old = torch.where(change,active,old)
        occupied = occupied.bool()|change
        refine = confirmed & ready.bool() & (delta<=.08)
        active = torch.where(refine,.75*active+.25*theta,active)
        active = torch.where(confirmed & (~ready.bool()|change),theta,active)
        self.state = torch.stack([old,occupied.float(),active,(ready.bool()|confirmed).float(),change.float()],1)
        empty = self.net(self.x,'erased')
        full = retrieve(self.x,empty,old,**CFG)
        return torch.where(occupied[:,None,None],full[:,-1],empty[:,-1])


def main():
    torch.set_num_threads(4)
    c.check()
    sensor,net = load(0,'cpu')[:2]
    s = Stream(sensor,net)
    b = make(427001,8)
    frames = torch.tensor(b.visible).flatten(0,1)
    styles = torch.tensor(b.style).repeat(6,1)
    states,outputs,codes = [],[],[]
    for frame in frames.unbind(1):
        outputs.append(s.push(render(frame,styles)))
        states.append(s.state)
        codes.append(s.x[:,-1])
    x = torch.stack(codes,1)
    assert s.x.size(1)==13
    torch.testing.assert_close(torch.stack(states,1),c.memory(x),rtol=0,atol=1.e-6)
    p = torch.stack(outputs,1)
    assert p.shape==(48,46,3,2) and torch.isfinite(p).all()
    events = torch.stack(states,1).unflatten(0,(6,8))
    print('input images -> predictions',tuple(p.shape))
    print('A/B/C/D/E/F replacement counts in first base:',events[:,0,:,4].sum(1).int().tolist())
    print('one prediction (next 3 pixel centers):',p[32,-1].tolist())
    s.reset()
    assert s.x is None and s.state is None and s.last is None


if __name__=='__main__':
    main()
