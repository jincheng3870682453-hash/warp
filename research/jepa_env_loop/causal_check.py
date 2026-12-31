"""Independent per-frame check. Settle previous forecasts now, then issue new ones."""
import json
import numpy as np
import torch
from .experiment import HERE, put, load_wide, SEEDS
from .deadline import HORIZONS, episode, protocol
from .bank import solve, neighbor_ids, prefix
from .replicate import plan
from . import extra, fresh
from .guarded import WARM


@torch.no_grad()
def stream(w, banks, frames):
    dev=w.S0.device
    queue={}
    top=[]
    old=None
    calibration=torch.zeros(4,2,dtype=torch.float64,device=dev)
    totals=torch.zeros(4,3,dtype=torch.float64,device=dev)
    lead=torch.tensor(HORIZONS,device=dev)
    count=0
    for t,img in enumerate(frames):
        x=torch.as_tensor(img,device=dev,dtype=torch.float32)[None,None]/255.
        y=w.target_encode(x)
        top.append(w.encode(x))
        top=top[-3:]
        if t<2:
            continue
        if t==2:
            ids=neighbor_ids(banks[8],torch.cat(top).mean(0))
            weights=torch.stack([solve([banks[h][i] for i in ids]) for h in HORIZONS])
            w.S0.copy_(weights)
        if t>=10:
            if len(queue[t])!=4:
                raise ValueError('not all forecasts were issued')
            due=torch.stack([queue[t][h] for h in HORIZONS])
            del queue[t]
            totals+=(due-y).double().square().mean(2)
            d=(due[:,1]-due[:,0]).double()
            calibration[:,0]+=(d*(y-due[:,0]).double()).sum(1)
            calibration[:,1]+=d.square().sum(1)
            count+=1
        # Targets at t have just been revealed. No information beyond t is loaded.
        pred=w.predict_from_past(top)[0]
        weight=torch.zeros(4,device=dev) if count<WARM else (
            calibration[:,0]/calibration[:,1].clamp_min(1e-15)).clamp(0,1).float()
        adaptive=y+(pred-y)*weight[:,None]
        fixed=torch.stack([y.expand(4,-1),pred,adaptive],1)
        for j,h in enumerate(HORIZONS):
            if 10<=t+h<len(frames):
                queue.setdefault(t+h,{})[h]=fixed[j].clone()
    if queue or count!=390:
        raise ValueError('unmatured or missing forecasts')
    return ids,(totals/count).cpu().numpy()


@torch.no_grad()
def run():
    if protocol()!=json.loads((HERE/'deadline_lock.json').read_text('utf-8')):
        raise ValueError('changed protocol')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    old={k:extra.read(k) for k in extra.EXTRA}
    new={k:fresh.read(k) for k in extra.EXTRA}
    expected=json.loads((HERE/'deadline_episodes.json').read_text('utf-8'))
    checked=[]
    for seed in SEEDS:
        w=load_wide(seed)
        banks={h:[] for h in HORIZONS}
        for h in HORIZONS:
            for task,i in plan()[0]:
                x=torch.as_tensor(old[task][i],device=w.S0.device,dtype=torch.float32)[:,None]/255.
                episode(w,banks[h],x,h,True)
        for task in extra.EXTRA:
            for i,x in enumerate(new[task]):
                row=next(r for r in expected if r['seed']==seed and r['task']==task and r['episode']==i+24)
                ids,v=stream(w,banks,x)
                if ids!=row['8']['ids']:
                    raise ValueError('prefix mismatch')
                ref=np.array([[row[str(h)][k] for k in ('hold','raw','adaptive')] for h in HORIZONS])
                np.testing.assert_allclose(v,ref,rtol=.001,atol=1e-10)
                checked.append(dict(seed=seed,task=task,episode=i+24,max_relative=float(abs(v/ref-1).max())))
            print('checked',seed,task,'max relative',max(r['max_relative'] for r in checked),flush=True)
    put(HERE/'causal_check.json',dict(episodes=24,seed_count=len(SEEDS),targets=9360,
        values_checked=len(checked)*12,max_relative=max(r['max_relative'] for r in checked),checks=checked))


if __name__=='__main__':
    run()
