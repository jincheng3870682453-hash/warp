"""Prospective replication: random mix of two new tasks, no task labels fed to any head."""
import argparse
import json

import numpy as np
import torch

from . import extra, data
from .experiment import HERE, digest, put, SEEDS, protocol, load_wide, velocity
from .bank import K, ALPHA, solve, choose, prefix, record
from .loop import H, predict, contexts, reveal, mse

CONTROLS=('hold','pooled','recent','clock','speed','unconditional')
TRAIN=12


def plan():
    rng=np.random.default_rng(43661)
    ordered=[[(k,i) for k in extra.EXTRA for i in range(s,s+TRAIN)] for s in (0,TRAIN)]
    for part in ordered:
        rng.shuffle(part)
    return ordered


def spec():
    files=['extra.py','extra_sources.json','bank.py','replicate.py','protocol.json',
           'screw_driver.npz','towel.npz','screw_driver.json','towel.json']
    return dict(sha={f:digest(HERE/f) for f in files},
        split='first 12 train per task; next 12 frozen. Each episode cropped to first 400 frames',
        input='joint random presentation, labels for splitting and scoring only',
        selection='mean of first 3 encoded frames nearest K previous episodes by Euclidean distance',
        primary='neighbor vs all-pooled MSE on 24 frozen episodes; negative gain means routing failed',
        secondary=list(CONTROLS),K=K,alpha=ALPHA,base_seeds=list(SEEDS),h=H,
        resampling='10k paired bootstrap episode resamples stratified within tasks',
        ordering=[[[k,i] for k,i in part] for part in plan()])


@torch.no_grad()
def trial(w,entries,x,learn):
    """Only the experiment harness knows the task / episode names."""
    sig=prefix(w,x[:3])
    head,indices=choose(w,entries,sig)
    ctx,_=contexts(w,x[:-H])
    cur,delta=velocity(w,x[:-H])
    out={'hold':cur}
    if entries:
        matched=[entries[i] for i in indices]
        out['neighbor']=predict(ctx,head)
        out['recent']=predict(ctx,solve(entries[-K:]))
        out['pooled']=predict(ctx,solve(entries))
        changes=torch.stack([e.change for e in matched])
        # Time-aligned teacher change, vs pooling all lags of the matching episodes.
        out['clock']=cur+changes.mean(0)
        out['unconditional']=cur+changes.mean((0,1))
        beta=sum(e.cross for e in matched)/sum(e.power for e in matched).clamp_min(1e-12)
        out['speed']=cur+delta*beta
    else:
        for k in ['neighbor',*CONTROLS]:
            out[k]=cur
    current,future=reveal(w,x)
    errors={k:float(mse(p,future)) for k,p in out.items()}
    if learn:
        entries.append(record(ctx,sig,current,future))
    return dict(n=len(future),ids=indices,mse=errors)


def stats(rows):
    rng=np.random.default_rng(67308)
    tasks=list(extra.EXTRA)
    def order(seed,k):
        sub=[r for r in rows if not r['learn'] and r['seed']==seed and r['task']==k]
        sub.sort(key=lambda q:q['episode'])
        if [r['episode'] for r in sub]!=list(range(TRAIN,TRAIN*2)) or any(r['n']!=390 for r in sub):
            raise ValueError('lost or malformed episode')
        return sub
    arr={c:np.asarray([[[r['mse'][c] for r in order(s,k)] for k in tasks] for s in SEEDS])
         for c in ['neighbor',*CONTROLS]}
    summary={}
    for label,which in [('all',[0,1]),(tasks[0],[0]),(tasks[1],[1])]:
        idx=np.hstack([i*TRAIN+rng.integers(TRAIN,size=(10000,TRAIN)) for i in which])
        a={k:v.mean(0).flatten() for k,v in arr.items()}
        comp={}
        for ctl in CONTROLS:
            f,z=a['neighbor'][idx].mean(1),a[ctl][idx].mean(1)
            b=100*(1-f/z)
            x,y=arr['neighbor'][:,which,:],arr[ctl][:,which,:]
            comp[ctl]=dict(gain_pct=float(100*(1-x.mean()/y.mean())),
                ci95_pct=np.quantile(b,[.025,.975]).tolist(),
                wins=int((x.mean(0)<y.mean(0)).sum()),
                seed_gain_pct=(100*(1-x.mean((1,2))/y.mean((1,2)))).tolist())
        test_rows=[r for r in rows if not r['learn'] and tasks.index(r['task']) in which]
        summary[label]=dict(episodes=len(which)*TRAIN,
            matched_fraction=float(np.mean([r['same'] for r in test_rows])/K),
            mse={c:float(v[:,which,:].mean()) for c,v in arr.items()},paired=comp)
    return summary


@torch.no_grad()
def run(action):
    if protocol()!=json.loads((HERE/'protocol.json').read_text('utf-8')):
        raise ValueError('changed parent')
    lock=HERE/'replication_lock.json'
    if action=='lock':
        put(lock,spec())
        return
    if spec()!=json.loads(lock.read_text('utf-8')):
        raise ValueError('replication changed')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    arrays={k:extra.read(k) for k in extra.EXTRA}
    if len({data.SHA(x.tobytes()) for a in arrays.values() for x in a})!=48:
        raise ValueError('duplicate source')
    rows=[]
    for seed in SEEDS:
        w=load_wide(seed)
        entries=[]
        train,test=plan()
        for learn,part in [(True,train),(False,test)]:
            for k,i in part:
                x=torch.as_tensor(arrays[k][i],device=w.S0.device,dtype=torch.float32)[:,None]/255.
                before=len(entries)
                q=trial(w,entries,x,learn)
                if len(entries)!=before+int(learn) or any(j>=before for j in q['ids']):
                    raise ValueError('leakage')
                q.update(seed=seed,task=k,episode=i,learn=learn,same=sum(train[j][0]==k for j in q['ids']))
                rows.append(q)
        print('seed',seed,'updates',len(entries),'test',len(test),flush=True)
    out=stats(rows)
    put(HERE/'replication_episodes.json',rows)
    put(HERE/'replication_summary.json',out)
    for label,sub in out.items():
        print(label,sub['episodes'],'matched fraction',sub['matched_fraction'])
        for ctl,e in sub['paired'].items():
            print(ctl,round(e['gain_pct'],3),np.round(e['ci95_pct'],3),'wins',e['wins'],
                  'seeds',np.round(e['seed_gain_pct'],2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['lock','run'])
    run(ap.parse_args().action)
