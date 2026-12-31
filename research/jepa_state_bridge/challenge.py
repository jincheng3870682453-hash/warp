"""Independent follow-up on World.step: does a causal reset decision help after reappearance?"""
import io
import json
import sys
import numpy as np
import torch
from mjepa.world import World
from .audit import HERE,sha,pin
from .study import setup,check,save,load,LOCK
from .bridge import State,clear
from .gate import correct

COUNT=1024
SEED=552903
BRANCHES=['coast','reverse','turn','stop','drag']
METHODS=['normal','reset_at_return','gate','clear_latest','linear','wide_repeat','open_loop']
L=HERE/'challenge_lock.json'


def protocol():
    return dict(parent=sha(LOCK),prior_summary=sha(HERE/'summary.json'),
                code={p:sha(HERE/p) for p in ('gate.py','challenge.py')},
                frozen=[sha(HERE/f'bridge_s{i}.pt') for i in range(3)],
                design='independent of initial worlds. 4 visible, 3 missing, k4 and k5 observed, predict k7; no future with k>5 shown. 5 matched branches, original World.step. Equal weights not field frequencies.',
                bases=COUNT,seed=SEED,branches=BRANCHES,methods=METHODS,
                rule='at k4 reset memory iff actual student z is further from its k4 forecast than from last actual pre-gap z. No labels, thresholds or fitting. 128 extra floats while blind.',
                endpoint='one MSE per base; average over checkpoints and branches, 10000 paired cluster bootstrap resamples. Gate must beat both normal refresh and always resetting on first return, 95% lower >0; individual strata and other baselines exploratory.')


def bundle(seed):
    w=World(seed=seed,mu=0,g=0,e=1,bg_fresh=0,bg_persist=0,vscale=1).reset(128)
    w.st[...,:2]=w.rng.uniform(20,44,(128,3,2))
    w.st[...,2:]=w.rng.uniform(-1.3,1.3,(128,3,2))
    act=np.zeros(128,dtype='int64')
    past=[w.render()]+[w.step(act) for _ in range(3)]
    for kind in BRANCHES:
        q=w.clone()
        v=q.st[...,2:]
        if kind=='reverse':
            v*=-1
        if kind=='turn':
            v[:]=np.stack([-v[...,1],v[...,0]],axis=-1)
        if kind=='stop':
            v[:]=0
        if kind=='drag':
            q.set_rule(mu=.20)
        for _ in range(3):
            q.step(act)
        # The caller can consult the target generator only after prediction.
        yield kind,past,q.step(act),q.step(act),q


def predictions(m,b,past,x4,x5):
    dev=b.origin.device
    zs=[m.encode(x.to(dev)) for x in past]
    s=b.observe(torch.stack(zs,1))
    last=s.z
    blind=b.run(s,3)
    obs4=m.encode(x4.to(dev))
    guard,mask=correct(b,blind,last,obs4)
    normal=b.see(blind,obs4)
    obs5=m.encode(x5.to(dev))
    out={}
    for name,start in [('normal',normal),('reset_at_return',clear(normal)),('gate',guard)]:
        updated=b.see(start,obs5)
        out[name]=b.read(b.run(updated,2))
    out['clear_latest']=b.read(b.run(b.start(obs5),2))
    out['linear']=b.read(State(obs5-b.origin+2*(obs5-obs4),None))
    out['wide_repeat']=m.predict_from_past([obs4,obs4,obs5])[:,1]
    out['open_loop']=b.read(b.run(s,7))
    selected=torch.where(mask[:,None],out['reset_at_return'],out['normal'])
    assert torch.equal(out['gate'],selected)
    return out,mask


@torch.no_grad()
def run():
    check()
    assert json.loads(L.read_bytes())==protocol()
    seed_rows=[]
    for i in range(3):
        m,b,_=load(i)
        blocks=[]
        for ib in range(COUNT//128):
            per=[]
            for name,past,x4,x5,q in bundle(SEED+ib):
                out,mask=predictions(m,b,past,x4,x5)
                # Score only after forecasts are frozen.
                act=np.zeros(128,dtype='int64')
                q.step(act)
                target=m.target_encode(q.step(act).to(b.origin.device)).double()
                err=[(out[k].double()-target).square().mean(1) for k in METHODS]
                per.append(torch.stack(err+[mask.double()],1).cpu().numpy())
            blocks.append(np.stack(per))
        seed_rows.append(np.concatenate(blocks,1))
    raw=np.stack(seed_rows)
    assert raw.shape==(3,5,COUNT,8) and np.isfinite(raw).all()
    buf=io.BytesIO()
    np.savez_compressed(buf,per_base=raw)
    pin(HERE/'challenge_rows.npz',buf.getvalue())
    rng=np.random.default_rng(61300)
    result={}
    for key,rows in list(zip(BRANCHES,raw.mean(0)))+[('mixture',raw.mean((0,1)))]:
        avg=rows.mean(0)
        stats=dict(zip(METHODS+['reset_rate'],avg.tolist()))
        samples=np.concatenate([rows[rng.integers(COUNT,size=(100,COUNT))].mean(1) for _ in range(100)])
        for j,ref in enumerate(METHODS):
            if ref=='gate':
                continue
            ci=np.quantile(100*(1-samples[:,2]/samples[:,j]),[.025,.975])
            stats['vs_'+ref]=[100*(1-avg[2]/avg[j]),*ci.tolist()]
        result[key]=stats
        print(key,'reset',round(avg[-1],4),'mean MSE x1000',np.round(1000*avg[:-1],4),
              'gain vs normal/reset',np.round([stats['vs_normal'],stats['vs_reset_at_return']],3))
    ok=all(result['mixture']['vs_'+key][1]>0 for key in METHODS[:2])
    print('mixed gate endpoint:',ok)
    save('challenge.json',dict(lock=sha(L),rows=sha(HERE/'challenge_rows.npz'),
         mixed_pass=ok,order=METHODS+['reset_rate'],groups=result))


if __name__=='__main__':
    setup()
    if sys.argv[1:] == ['lock']:
        check()
        save(L.name,protocol())
    elif sys.argv[1:] == ['run']:
        run()
    else:
        raise ValueError('choose lock or run')
