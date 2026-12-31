"""Paired prequential scoring. No future, event marker, group or control flag to the agent."""
import sys
import numpy as np
import torch
from .audit import HERE,sha
from .worlds import ARMS,assert_histories,make,T
from .study import N,D,load,setup,SEEDS,npz,save,check,LOCK
from .model import forecast,turn,lag,future,H,encode
from .baselines import predict

FIELDS=['overall','A','B','C','D','E','F','D_late','E_late','first_delay','return_delay',
        'id0','id1','B_id','C_id','D_id','B_tail','C_tail','cutoff','fresh_delay']


def gather(x,t,k=1):
    """x [n,time,...]; returns [n,k,...]."""
    return x[torch.arange(len(t),device=t.device)[:,None],
             t[:,None]+torch.arange(k,device=t.device)]


def delay(mse,start):
    success=gather(mse,start,10)<.25
    triples=success.unfold(1,3,1).all(-1)
    return ((~triples).cumprod(1)).sum(1).double()


def identify(p,y,j):
    # Inputs p and y [6,n,time,3,2]. Alternatives revealed to scorer only.
    forecast=torch.stack([gather(x,j)[:,0] for x in p[1:4]],1)
    targets=torch.stack([gather(x,j)[:,0] for x in y[1:4]],1)
    costs=(forecast[:,:,None]-targets[:,None]).square().mean((-1,-2))
    win=(costs==costs.amin(2,keepdim=True)).double()
    return win/win.sum(2,keepdim=True)


def score(pred,truth,j,k,strict=True):
    p=pred.unflatten(0,(6,len(j))).double()
    y=truth.unflatten(0,(6,len(j))).double()
    e=(p[:,:,:-H]-y).square().mean((-1,-2))
    c0=identify(p,y,j)
    c1=identify(p,y,j+1)
    if strict:
        assert torch.equal(gather(p[1],j),gather(p[2],j)) and torch.equal(gather(p[1],j),gather(p[3],j))
        assert torch.equal(c0[:,0],c0[:,1]) and torch.equal(c0[:,0],c0[:,2])
        assert torch.equal(gather(p[4],k-1),gather(p[5],k-1))
    def window(i,t,w=6):
        return gather(e[i],t,w).mean(1)
    id1=c1.diagonal(dim1=1,dim2=2)
    rows=[e[:,:,8:].mean((0,2)),e[0,:,8:].mean(1),
          *[window(i,j+1) for i in [1,2,3]],window(4,k),window(5,k),
          window(3,j+3,4),window(4,k+3,4),delay(e[3],j),delay(e[4],k),
          c0.diagonal(dim1=1,dim2=2).mean(1),id1.mean(1),*id1.unbind(1),
          window(1,j+5,4),window(2,j+5,4),window(3,j,1),delay(e[5],k)]
    return torch.stack(rows,1).cpu().numpy(),c1.cpu().numpy()


def outputs(x,agent,plain,settings):
    return dict(agent=agent(x),erased=agent(x,'erased'),alien=agent(x,'alien'),
                plain=plain(x),**predict(x,settings))


@torch.no_grad()
def run(i,label):
    sensor,agent,plain,settings=load(i)
    dataset=make(SEEDS[label],N,shift=label=='shift')
    verified=assert_histories(dataset)
    totals={}
    cache={}
    rms=[]
    for start in range(0,N,128):
        b=dataset.subset(start,start+128)
        x=sensor.stream(b)
        rms.append((x-torch.as_tensor(b.visible,device=D)).square().mean().item())
        n=x.size(1)
        x=x.flatten(0,1)
        # Emit all ordinary forecasts before the scorer receives any labels.
        all_p=outputs(x,agent,plain,settings)
        if start==0:
            # Leave a small raw audit fixture of the real model input/output.
            cache['x']=x.unflatten(0,(6,n))[:,:12].cpu().numpy()
            cache['p']=all_p['agent'].unflatten(0,(6,n))[:,:12].cpu().numpy()
            cache['clean']=b.true[:,:12]
            cache['j']=b.j[:12]
            cache['k']=b.k[:12]
        j,k=[torch.as_tensor(z,device=D) for z in (b.j,b.k)]
        truth=future(torch.as_tensor(b.true,device=D).flatten(0,1))
        # Diagnostic oracle of WHEN to freeze the old law; never fed to an ordinary method.
        v=x-lag(x,1)
        phi=turn(v)
        pre=gather(phi,j.repeat(6)-8,8).mean(1,keepdim=True)
        all_p['lock_old']=forecast(x,v,pre.expand(-1,x.size(1)))
        for name,p in all_p.items():
            rows,cm=score(p,truth,j,k,strict=(name!='alien'))
            assert np.isfinite(rows).all()
            totals.setdefault(name,[]).append(rows)
            if name=='agent':
                totals.setdefault('confusion',[]).append(cm)
        # Shuffled episodes do not belong to a control arm by construction.
    fields={key:np.concatenate(v) for key,v in totals.items()}
    filename=f'{label}_s{i}'
    npz(filename+'.npz',dict(**fields,**{'raw_'+k:v for k,v in cache.items()}))
    save(filename+'.json',dict(source=sha(LOCK),rows=sha(HERE/(filename+'.npz')),fields=FIELDS,
           base_count=N,identical_shocks=verified,sensor_rmse=float(np.sqrt(np.mean(rms))),
           cutoffs='identical BCD at shock; E/F before second event; all targets strictly after prediction'))
    print(i,label,dict(zip(FIELDS,np.round(fields['agent'].mean(0),4).tolist())),flush=True)


if __name__=='__main__':
    setup()
    check()
    for i in (map(int,sys.argv[1:]) if sys.argv[1:] else range(3)):
        for label in ('test','shift'):
            run(i,label)
