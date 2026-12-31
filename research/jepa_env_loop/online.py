"""Frame API and replay CLI: learn a change relative to the latest teacher observation."""
import argparse
from collections import deque
import json
from pathlib import Path
import numpy as np
import torch
from .bank import record, choose
from .deadline import HORIZONS
from .guarded import Trust
from .loop import Context
from .experiment import load_wide


class Online:
    """The encoder is fixed. Begin a new episode, push measured frames, end to commit feedback.

    Only the latest 3 embeddings, h pending forecasts and current-episode training
    keys are retained. learn=False freezes cross-episode learning, not local trust.
    """
    def __init__(self,model,h=1,capacity=24):
        if h not in HORIZONS or capacity<8:
            raise ValueError('require h=1,2,4,8 and at least 8 memory slots')
        self.w=model
        self.h=h
        self.bank=deque(maxlen=capacity)
        self.active=False
        self.device=model.S0.device
        self.index=torch.tensor([HORIZONS.index(h)],device=self.device)
        self.action=torch.zeros_like(self.index)

    def begin(self,learn=True):
        if self.active:
            raise RuntimeError('already running')
        self.active=True
        self.learn=learn
        self.past=deque(maxlen=3)
        self.trust=Trust()
        self.t=-1
        self.pending={}
        self.pairs=[]
        self.count=0
        self.total=torch.zeros(3,device=self.device,dtype=torch.float64)

    @torch.no_grad()
    def push(self,image):
        if not self.active:
            raise RuntimeError('call begin first')
        if image.shape!=(1,64,64) or image.dtype!=torch.float32 or image.device!=self.device:
            raise ValueError('a single float32 [1,64,64] frame on the model device is required')
        if not image.isfinite().all() or image.min()<0 or image.max()>1:
            raise ValueError('invalid frame')
        self.t+=1
        t=self.t
        self.past.append(self.w.encode(image[None]))
        if t<2:
            return None
        if t==2:
            self.sig=torch.cat(list(self.past)).mean(0)
            self.head,self.ids=choose(self.w,list(self.bank),self.sig)
        if t<10-self.h:
            return None
        present=self.w.target_encode(image[None])
        error=None
        if t in self.pending:
            key,then,raw,issued=self.pending.pop(t)
            self.trust.update(raw-then,present-then)
            errors=(torch.cat([then,raw,issued])-present).double().square().mean(1)
            self.total+=errors
            self.count+=1
            error=errors[2]
            if self.learn:
                self.pairs.append((key,then,present))
        z=list(self.past)
        k=self.w.key(self.w.observe(z,'signed'),self.action,self.index,z)
        raw=present if self.head is None else present+k@self.head.T
        weight=self.trust.weight(1.)
        issued=present+weight*(raw-present)
        self.pending[t+self.h]=(k,present,raw,issued)
        return dict(time=t,for_time=t+self.h,forecast=issued[0].clone(),
                    matured_mse=error,weight=weight,settled=self.count)

    @torch.no_grad()
    def end(self):
        if not self.active:
            raise RuntimeError('no episode')
        self.active=False
        if not self.count:
            raise ValueError('provide at least 11 frames')
        if self.learn:
            k,n,y=[torch.cat(seq) for seq in zip(*self.pairs)]
            self.bank.append(record(Context(k,n,self.sig),self.sig,n,y))
        h,r,g=(self.total/self.count).tolist()
        self.pending.clear()
        self.pairs.clear()
        return dict(h=self.h,scored=self.count,entries=len(self.bank),ids=self.ids,hold=h,
                    raw=r,adaptive=g,gain_pct=(100*(1-g/h) if h else None))


def feed(engine,arr,learn):
    engine.begin(learn)
    for img in arr:
        pixel=torch.as_tensor(img.copy(),device=engine.device,dtype=torch.float32)[None]/255.
        engine.push(pixel)
    return engine.end()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,help='uint8 .npy [episodes,time,64,64]; 50 Hz for quoted ms')
    ap.add_argument('--train',type=int,help='split by complete episode')
    ap.add_argument('--h',type=int,choices=HORIZONS,default=1)
    ap.add_argument('--seed',type=int,choices=(0,1,2),default=0)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    a=ap.parse_args()
    if a.input:
        x=np.load(a.input,mmap_mode='r',allow_pickle=False)
        if (not isinstance(x,np.ndarray) or x.dtype!=np.uint8 or x.ndim!=4 or x.shape[2:]!=(64,64)
            or x.shape[1]<11 or a.train is None or not 0<a.train<len(x)):
            ap.error('need uint8 .npy [N,T>=11,64,64] and 0 < --train < N')
        n=a.train
    else:
        if a.train is not None:
            ap.error('--train requires --input')
        from . import extra, fresh
        x=np.concatenate([extra.read('screw_driver')[:3],fresh.read('screw_driver')[:1]])
        n=3
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    engine=Online(load_wide(a.seed,a.device),h=a.h)
    errors=[]
    for j,arr in enumerate(x):
        rec=feed(engine,arr,j<n)
        print(json.dumps(dict(episode=j,learn=j<n,**rec)),flush=True)
        if j>=n:
            errors.append([rec['hold'],rec['adaptive']])
    b,c=np.mean(errors,axis=0)
    print('held-out episodes',len(errors),'relative MSE reduction (%)',100*(1-c/b) if b else 'undefined')
