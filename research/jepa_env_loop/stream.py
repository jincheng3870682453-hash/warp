"""Frame-by-frame replay, or pass --input [episodes,time,64,64] uint8 .npy from a 50Hz camera."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from .bank import LiveReplay
from .experiment import HERE, put, load_wide, SEEDS, get_archive
from .replicate import plan, spec
from . import extra


def frames(replay, episode, learn):
    replay.begin(learn)
    matured=[]
    pending=0
    for i,img in enumerate(episode):
        # Consume just one frame. Never give the engine the video array.
        x=torch.as_tensor(img.copy(), device=replay.w.S0.device, dtype=torch.float32)[None]/255.
        item=replay.push(x)
        if i<2:
            if item is not None:
                raise ValueError('too early')
            continue
        if item['for_time']!=i+8 or item['time']!=i:
            raise ValueError('wrong timestamp')
        pending+=1
        if item['matured_mse'] is not None:
            pending-=1
            matured.append(item['matured_mse'])
    rec=replay.end()
    if len(matured)!=len(episode)-10 or pending!=8:
        raise ValueError('incorrect timing')
    np.testing.assert_allclose(float(torch.stack(matured).mean()),rec['mse'],rtol=1e-8)
    return rec


def check(seeds,device):
    if json.loads((HERE/'replication_lock.json').read_text('utf-8'))!=spec():
        raise ValueError('changed replication lock')
    source={k:extra.read(k) for k in extra.EXTRA}
    rows=json.loads((HERE/'replication_episodes.json').read_text('utf-8'))
    verification=[]
    for seed in seeds:
        start=time.monotonic()
        replay=LiveReplay(load_wide(seed,device))
        diffs=[]
        results=[]
        train,test=plan()
        for learn,order in [(True,train),(False,test)]:
            for j,(k,i) in enumerate(order):
                ref=next(r for r in rows if r['seed']==seed and r['task']==k and r['episode']==i)
                if learn!=ref['learn']:
                    raise ValueError('split mismatch')
                actual=frames(replay,source[k][i],learn)
                if actual['ids']!=ref['ids'] or actual['entries']!=(j+1 if learn else len(train)):
                    raise ValueError('bank mismatch')
                for measured,control in [('mse','neighbor'),('hold','hold')]:
                    v=ref['mse'][control]
                    diffs.append(abs(actual[measured]/v-1))
                    np.testing.assert_allclose(actual[measured],v,rtol=.001,atol=1e-10)
                results.append(dict(task=k,episode=i,learn=learn,**actual))
                if (j+1)%12==0:
                    print('seed',seed,'train' if learn else 'test',j+1,'episodes',round(time.monotonic()-start,1),'s',flush=True)
        print('max relative error',max(diffs),flush=True)
        verification.append(dict(seed=seed,max_relative_difference=max(diffs),rows=results))
    if tuple(seeds)==SEEDS and device=='cuda':
        put(HERE/'stream_check.json',verification)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,help='ordered uint8 .npy [N,T,64,64]')
    ap.add_argument('--train',type=int,help='number of initial episodes permitted to update')
    ap.add_argument('--verify',action='store_true',help='run the complete chronological replication')
    ap.add_argument('--seed',type=int,choices=SEEDS)
    ap.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    a=ap.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if a.verify:
        if a.input or a.train is not None:
            ap.error('do not mix verification with new data')
        check([a.seed] if a.seed is not None else SEEDS,a.device)
        return
    if a.input:
        x=np.load(a.input,allow_pickle=False,mmap_mode='r')
        if (not isinstance(x,np.ndarray) or x.ndim!=4 or x.shape[2:]!=(64,64) or
                x.shape[1]<11 or x.dtype!=np.uint8 or a.train is None or not 0<a.train<len(x)):
            ap.error('require uint8 .npy [N,T>=11,64,64] with 0 < --train < N')
        count=a.train
    else:
        if a.train is not None:
            ap.error('--train requires --input')
        src=extra.read('screw_driver')
        x=src[[0,1,2,12]]
        count=3
    replay=LiveReplay(load_wide(a.seed or 0,a.device))
    scores=[]
    for i,ep in enumerate(x):
        rec=frames(replay,ep,i<count)
        print(json.dumps(dict(episode=i,train=i<count,**rec)),flush=True)
        if i>=count:
            scores.append([rec['mse'],rec['hold']])
    m,h=np.mean(scores,axis=0)
    print('frozen episodes:',len(scores),'MSE:',m,'hold:',h,'gain (%)',100*(1-m/h) if h>0 else 'undefined')


if __name__=='__main__':
    main()
