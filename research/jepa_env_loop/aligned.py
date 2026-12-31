"""Post-hoc sensitivity: remove the student vs teacher present-frame calibration gap."""
import json
import numpy as np
import torch
from .experiment import HERE, load_wide, put, SEEDS
from .deadline import make, teacher, adapt, HORIZONS, summarize, protocol
from .bank import record, neighbor_ids, solve
from .loop import Context, mse, predict
from .replicate import plan
from . import extra, fresh


@torch.no_grad()
def aligned(w,bank,x,h,update):
    original,cur=make(w,x[:-h],h)
    # Identical keys, inputs, ridge and train/test identities. Change only the residual anchor.
    ctx=Context(original.key,cur,original.signature)
    if update:
        bank.append(record(ctx,ctx.signature,cur,teacher(w,x[10:])))
        return
    ids=neighbor_ids(bank,ctx.signature)
    raw=predict(ctx,solve([bank[i] for i in ids]))
    truth=teacher(w,x[10:])
    y,a=adapt(h,cur,raw,truth)
    return dict(ids=ids,n=len(cur),hold=float(mse(cur,truth)),raw=float(mse(raw,truth)),
                adaptive=float(mse(y,truth)),mean_weight=float(a.mean()))


def main():
    if protocol()!=json.loads((HERE/'deadline_lock.json').read_text('utf-8')):
        raise ValueError('changed original protocol')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    old={k:extra.read(k) for k in extra.EXTRA}
    new={k:fresh.read(k) for k in extra.EXTRA}
    rows=[]
    for s in SEEDS:
        w=load_wide(s)
        def x(a):
            return torch.as_tensor(a,device=w.S0.device,dtype=torch.float32)[:,None]/255.
        sub={(k,i):dict(seed=s,task=k,episode=i+24) for k in new for i in range(12)}
        for h in HORIZONS:
            bank=[]
            for task,i in plan()[0]:
                aligned(w,bank,x(old[task][i]),h,True)
            for (task,i),r in sub.items():
                r[str(h)]=aligned(w,bank,x(new[task][i]),h,False)
            if len(bank)!=24:
                raise ValueError('bank changed')
        rows.extend(sub.values())
    baseline=json.loads((HERE/'deadline_episodes.json').read_text('utf-8'))
    for a,b in zip(rows,baseline,strict=True):
        for j in ['seed','task','episode']:
            if a[j]!=b[j]:
                raise ValueError('different test samples')
        for h in HORIZONS:
            first,second=a[str(h)],b[str(h)]
            if first['ids']!=second['ids'] or first['hold']!=second['hold']:
                raise ValueError('not a matched control')
    out=summarize(rows)
    put(HERE/'aligned_episodes.json',rows)
    put(HERE/'aligned_summary.json',out)
    print('Post-hoc, reuses deadline episodes. Teacher-anchored residual.')
    for h in HORIZONS:
        for m in ('raw','adaptive'):
            e=out['comparisons'][f'{m}{h} vs hold{h}']
            print(h,m,'gain',round(e['gain_pct'],3),np.round(e['ci95_pct'],3),'wins',e['wins'])


if __name__=='__main__':
    main()
