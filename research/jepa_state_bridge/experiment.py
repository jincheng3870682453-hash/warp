"""Forward interventions. Outcomes are evaluated only after all forecasts have been made."""
import io
import numpy as np
import torch
from .audit import HERE,pin,sha
from .bridge import State,clear
from .worlds import scenes,paired_codes,xy,check_pair
from .study import N,SPLITS,DEVICE,LOCK,load,save

TASKS={'carry':('carry',3,4),'blind':('blind',3,11),
       'long':('carry',5,4),'reverse':('reverse',3,7)}


def flip(x):
    if len(x)%2:
        raise ValueError('pair batch required')
    return torch.cat(x.chunk(2)[::-1],dim=0)


def swap(s):
    return State(s.z,flip(s.memory))


def tied(z):
    a,b=z.chunk(2)
    return torch.equal(a,b)


def parallel(fn,*args):
    """Execute each independent side with identical batch shape and row ordering."""
    return torch.cat([fn(*part) for part in zip(*(x.chunk(2) for x in args))])


def conventional(m,z,gap,h):
    """Three-frame standard entry and a separately labeled streaming diagnostic."""
    if gap:
        blank=parallel(m.encode,z.new_zeros(len(z),1,64,64))
        zs=torch.cat([z,blank[:,None].expand(-1,gap,-1)],1)
    else:
        zs=z
    past=list(zs[:,-3:].unbind(1))
    assert all(map(tied,past))
    index=(1,2,4,8).index(h)
    out={'standard':parallel(lambda *p:m.predict_from_past(list(p))[:,index],*past)}
    # The native streaming variant is not the checkpoint's default inference path.
    s=parallel(m.advance,zs[:,0],zs[:,0])
    for code in zs[:,1:].unbind(1):
        s=parallel(m.advance,s,code)
    a=torch.zeros(len(z),device=z.device,dtype=torch.long)
    cur,r=s.chunk(2,-1)
    for name,memory in [('native',r),('native_clear',torch.zeros_like(r)),('native_swap',flip(r))]:
        out[name]=parallel(lambda st,act,*p:m.predict(st,act,act+index,list(p)),torch.cat([cur,memory],-1),a,*past)
    assert tied(out['standard']) and tied(out['native_clear'])
    assert torch.equal(flip(out['native']),out['native_swap'])
    if gap and h+gap in (1,2,4,8):
        past=list(z[:,-3:].unbind(1))
        out['wide_direct']=parallel(lambda *p:m.predict_from_past(list(p))[:,(1,2,4,8).index(h+gap)],*past)
    return out


def forecast(m,b,z,gap,k):
    """k counts all silent ticks since last observation, including the gap."""
    s=b.observe(z)
    assert tied(s.z)
    def run(st,d=k):
        return parallel(lambda a,r:b.read(b.run(State(a,r),d)),*st)
    out={'keep':run(s),'clear':run(clear(s)),'swap':run(swap(s)),'hold':run(s,0)}
    out['linear']=b.read(State(s.z+(z[:,-1]-z[:,0])*(k/(z.shape[1]-1)),s.memory))
    out['shuffle']=run(State(s.z,s.memory.roll(1,0)))
    if gap:
        out['skip_gap']=run(s,k-gap)
    if k-gap in (1,2,4,8):
        out.update(conventional(m,z,gap,k-gap))
    if not gap:
        early=b.observe(z[:,:-3])
        # Earlier intervention excludes a bypass through a hit in the last three frames.
        for name,old in [('early_swap',State(flip(early.z),flip(early.memory))),
                         ('early_clear',State(z[:,-3]-b.origin,torch.zeros_like(s.memory)))]:
            for frame in z[:,-3:].unbind(1):
                old=b.see(old,frame)
            out[name]=run(old)
        assert tied(out['early_clear']) and torch.equal(out['early_swap'],flip(out['keep']))
    assert tied(out['clear']) and tied(out['hold'])
    assert torch.equal(out['swap'],flip(out['keep']))
    return out


def stats(p,y,truth,probe):
    """Per-pair sufficient statistics. Choice scores each prediction on its own."""
    p,y=p.double(),y.double()
    dp=p.chunk(2)[0]-p.chunk(2)[1]
    dy=y.chunk(2)[0]-y.chunk(2)[1]
    if not torch.isfinite(p).all() or not (dy.square().sum(1)>0).all():
        raise RuntimeError('nonfinite output or identical target')
    def avg(a):
        return torch.stack(a.chunk(2)).mean(0)
    e=(p-y).square().mean(-1)
    choice=.5+.5*((p-flip(y)).square().mean(-1)-e).sign()
    ma,mb,w=probe
    px=(p-ma)@w+mb
    return torch.stack([.5+.5*(dp*dy).sum(-1).sign(),avg(choice),avg(e),
                        avg((px-truth).square().mean(-1)),(dp-dy).square().mean(-1),
                        dy.square().mean(-1),(dp==0).all(-1).double()],1).cpu().numpy()


@torch.no_grad()
def evaluate(i):
    m,b,probe=load(i)
    rows={}
    meta={}
    for label,(kind,width,steps) in TASKS.items():
        sc=scenes(SPLITS[label],N,kind,width=width,steps=steps)
        count=check_pair(sc)
        assert count==N
        past=paired_codes(m,sc.past)
        plans={}
        ticks=[4,7,11] if label=='blind' else ([7] if label=='reverse' else [4])
        for k in ticks:
            key=label+str(k)
            plans[key]=(k,forecast(m,b,past,sc.gap,k))
        if label in ('blind','reverse'):
            # The open-loop forecasts have been committed. Only now reveal k4 and k5.
            s=b.run(b.observe(past),3)
            two=paired_codes(m,sc.future[:,3:5])
            preds=plans[label+'7'][1]
            for j in range(2):
                s=b.see(s,two[:,j])
                preds['refresh'+str(j+1)]=b.read(b.run(s,3-j))
                preds['refresh_clear'+str(j+1)]=b.read(b.run(clear(s),3-j))
        if label=='blind':
            # Timing curve: forecast the same k=4 target at alternative internal ticks.
            s=b.observe(past)
            for j in (0,1,2,3,4,5,6,7,8,9,10,11):
                plans['blind4'][1]['tick'+str(j)]=b.read(b.run(s,j))
        meta[label]=dict(pixel_checked_pairs=count,paired_order='A block then B block',
                         latest_identical=width,blank=bool(sc.gap),steps=ticks)
        for key,(k,preds) in plans.items():
            pos=sc.future[:,k-1]
            y=codes(m,pos,True)
            truth=xy(pos).to(DEVICE)
            for name,p in preds.items():
                rows[key+'__'+name]=stats(p,y,truth,probe)
            rows[key+'__teacher']=stats(y,y,truth,probe)
            if key in ('carry4','blind4'):
                # Samples allow direct checking of both pair assignment and individual error.
                idx=torch.cat([torch.arange(32),torch.arange(N,N+32)]).to(DEVICE)
                for name,val in dict(target=y,truth=truth,**preds).items():
                    rows['raw__'+key+'__'+name]=val[idx].cpu().numpy()
        print(i,label,count,'pairs',flush=True)
    buf=io.BytesIO()
    np.savez_compressed(buf,**rows)
    dst=HERE/f'rows_s{i}.npz'
    pin(dst,buf.getvalue())
    save(f'eval_s{i}.json',dict(index=i,lock=sha(LOCK),tasks=meta,rows_sha256=sha(dst),
         columns=['match','choice','mse','centroid_mse','delta_error','delta_energy','identical_prediction'],
         paired_swap='exact; checked with torch.equal before scoring',rows=len(rows)))
