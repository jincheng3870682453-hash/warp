"""Reforecast identical targets at different decision deadlines (no feedback from the future)."""
import argparse
import json
import numpy as np
import torch
from . import extra, fresh, data
from .experiment import HERE, digest, put, SEEDS, load_wide
from .loop import Context, predict, mse, check_frames
from .bank import solve, neighbor_ids, record, prefix
from .replicate import plan, spec
from .guarded import WARM

HORIZONS=(1,2,4,8)


def protocol():
    if json.loads((HERE/'replication_lock.json').read_text('utf-8'))!=spec():
        raise ValueError('parent protocol changed')
    names=['deadline.py','guarded.py','fresh.py','fresh_sources.json',
           'fresh_screw_driver.npz','fresh_towel.npz','replication_lock.json']
    return dict(sha={name:digest(HERE/name) for name in names},
        units='50 Hz; lead times are deadlines for the latest available image, not measured hardware latency',
        train='same 24 episodes as replication training, 0..11 per task, no updates to the train bank in evaluation',
        evaluate='new 24 episodes, 24..35 per task. All comparisons share target frames j=10..399',
        keys='j-h-2, j-h-1, j-h; task labels excluded; same selected K episodes at every horizon',
        fit='per-horizon residual head on fixed keys, alpha .001; same training target indices for every h',
        baseline='teacher representation of j-h. Hold comparison isolates information freshness without any training.',
        guard='secondary: use past in-episode matured residuals to mix hold and raw head, 8 matured warmup',
        primary='h1 vs h8, separately for hold and frozen predictions. Secondary: matched-lead head vs hold, delayed feedback.',
        intervals='paired bootstrap within two tasks with 10000 resamples, fixed three seeds',
        seeds=list(SEEDS),horizons=list(HORIZONS))


@torch.no_grad()
def make(w,x,h):
    """x stops before final h frames. Rows are independent, each ending at time j-h."""
    if h not in HORIZONS:
        raise ValueError(h)
    check_frames(x)
    z=torch.cat([w.encode(m) for m in x.split(128)])
    first=10-h
    a,b,c=z[first-2:-2],z[first-1:-1],z[first:]
    s=w.observe((a,b,c),'signed')
    idx=torch.full((len(c),),HORIZONS.index(h),device=c.device,dtype=torch.long)
    key=w.key(s,torch.zeros_like(idx),idx,(a,b,c))
    now=teacher(w,x[first:])
    return Context(key,c,prefix(w,x[:3])),now


def teacher(w,x):
    return torch.cat([w.target_encode(m) for m in x.split(128)])


def adapt(h,now,raw,future):
    """For target j, the newest allowed error is the one for target j-h."""
    d=(raw-now).double()
    diff=(future-now).double()
    numerator=(d*diff).sum(1).cumsum(0)
    denominator=d.square().sum(1).cumsum(0)
    scale=(numerator/denominator.clamp_min(1e-15)).clamp(0,1)
    a=torch.zeros_like(scale)
    a[h:]=scale[:-h]
    a[:h+WARM-1]=0
    return now + (raw-now)*a[:,None].float(),a


@torch.no_grad()
def episode(w,bank,x,h,learn):
    ctx,cur=make(w,x[:-h],h)
    if learn:
        # No holdout x is passed through this branch.
        y=teacher(w,x[10:])
        bank.append(record(ctx,ctx.signature,cur,y))
        return
    ids=neighbor_ids(bank,ctx.signature)
    weights=solve([bank[i] for i in ids])
    yhat=predict(ctx,weights)
    y=teacher(w,x[10:])
    mixed,conf=adapt(h,cur,yhat,y)
    return dict(ids=ids,hold=float(mse(cur,y)),raw=float(mse(yhat,y)),adaptive=float(mse(mixed,y)),
                mean_weight=float(conf.mean()),n=len(y))


def summarize(rows):
    rng=np.random.default_rng(23951)
    expected=[(s,k,i) for s in SEEDS for k in extra.EXTRA for i in range(24,36)]
    if [(q['seed'],q['task'],q['episode']) for q in rows]!=expected:
        raise ValueError('missing rows')
    for q in rows:
        if any(q[str(h)]['ids']!=q['8']['ids'] or q[str(h)]['n']!=390 for h in HORIZONS):
            raise ValueError('not matched')
    values={f'{key}{h}':np.array([q[str(h)][key] for q in rows]).reshape(len(SEEDS),24)
            for key in ('hold','raw','adaptive') for h in HORIZONS}
    idx=np.hstack([base+rng.integers(0,12,(10000,12)) for base in (0,12)])
    def compare(f,g):
        u,v=values[f],values[g]
        a,b=u.mean(0),v.mean(0)
        boot=100*(1-a[idx].mean(1)/b[idx].mean(1))
        return dict(gain_pct=float(100*(1-a.mean()/b.mean())),ci95_pct=np.quantile(boot,[.025,.975]).tolist(),
                    wins=int((a<b).sum()),seed_gain_pct=(100*(1-u.mean(1)/v.mean(1))).tolist(),
                    task_gain_pct=[float(100*(1-a[i:i+12].mean()/b[i:i+12].mean())) for i in [0,12]])
    pairs=[(f'{k}{h}',k+'8') for k in ('hold','raw','adaptive') for h in (1,2,4)]
    pairs+=[(f'{k}{h}',f'hold{h}') for k in ('raw','adaptive') for h in HORIZONS]
    pairs+=[(f'adaptive{h}',f'raw{h}') for h in HORIZONS]
    pairs+=[('hold1','raw8'),('hold2','raw8'),('hold4','raw8')]
    return dict(episodes=24,j_per_episode=390,targets=9360,ms_per_frame=20,
                mse={k:float(v.mean()) for k,v in values.items()},
                comparisons={a+' vs '+b:compare(a,b) for a,b in pairs})


@torch.no_grad()
def main(action):
    lock=HERE/'deadline_lock.json'
    if action=='lock':
        put(lock,protocol())
        return
    if json.loads(lock.read_text('utf-8'))!=protocol():
        raise ValueError('changed protocol')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    old={k:extra.read(k) for k in extra.EXTRA}
    new={k:fresh.read(k) for k in extra.EXTRA}
    hashes={data.SHA(x.tobytes()) for a in [*old.values(),*new.values()] for x in a}
    if len(hashes)!=72:
        raise ValueError('repeated content')
    results=[]
    for s in SEEDS:
        w=load_wide(s)
        dev=w.S0.device
        def frames(v):
            return torch.as_tensor(v,device=dev,dtype=torch.float32)[:,None]/255.
        reports={(k,i):dict(seed=s,task=k,episode=i+24) for k in extra.EXTRA for i in range(12)}
        for h in HORIZONS:
            bank=[]
            for task,i in plan()[0]:
                episode(w,bank,frames(old[task][i]),h,True)
            for (k,i),report in reports.items():
                report[str(h)]=episode(w,bank,frames(new[k][i]),h,False)
            if len(bank)!=24:
                raise ValueError('training bank changed')
        print('seed',s,'matched',len(reports),'episodes',flush=True)
        results.extend(reports.values())
    out=summarize(results)
    put(HERE/'deadline_episodes.json',results)
    put(HERE/'deadline_summary.json',out)
    print('MSE',out['mse'])
    for pair,d in out['comparisons'].items():
        print(pair,round(d['gain_pct'],2),np.round(d['ci95_pct'],2),'wins',d['wins'],
              'per task',np.round(d['task_gain_pct'],2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['lock','run'])
    main(ap.parse_args().action)
