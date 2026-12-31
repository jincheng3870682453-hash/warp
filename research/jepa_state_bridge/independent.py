"""Independent checks: rebuild streaming predictions, compute error distances via NumPy, check summaries."""
import json
import numpy as np
import torch
from .audit import HERE,sha
from .study import setup,load,SPLITS,N,save,check
from .worlds import scenes,render
from .bridge import Stream,State
from .gate import GuardedStream
from .challenge import bundle,SEED,COUNT,L,protocol


def get(name):
    return json.loads((HERE/name).read_bytes())


def near(a,b,tol=2.e-10):
    np.testing.assert_allclose(a,b,rtol=tol,atol=tol)


def direct(p,y):
    """Use costs of two complete assignments, not inner product of differences."""
    n=len(p)//2
    p,y=p.astype('d'),y.astype('d')
    d=np.square(p-y).mean(1).reshape(2,n)
    r=np.square(p-np.roll(y,n,axis=0)).mean(1).reshape(2,n)
    match=np.where(r.sum(0)>d.sum(0),1.,np.where(r.sum(0)==d.sum(0),.5,0.))
    choice=((r>d)+.5*(r==d)).mean(0)
    return np.stack([match,choice,d.mean(0)],1)


def stream_pair(m,b,label,i,archive):
    dev=b.origin.device
    kind=label[:-1]
    sc=scenes(SPLITS[kind],N,kind,steps=4)
    # Replay as two separate sequences. No intervention until the split.
    s1,s2=Stream(m,b),Stream(m,b)
    def img(x):
        return render(x).to(dev)
    for j in range(sc.past.shape[1]):
        left,right=np.split(sc.past[:,j],2)
        s1.push(img(left))
        s2.push(img(right))
    u,v=s1.state,s2.state
    assert torch.equal(u.z,v.z)
    assert not torch.equal(u.memory,v.memory)
    predictions={}
    for name,r1,r2 in [('keep',u.memory,v.memory),('swap',v.memory,u.memory),
                       ('clear',torch.zeros_like(u.memory),torch.zeros_like(v.memory))]:
        s1.state=State(u.z,r1)
        s2.state=State(v.z,r2)
        for _ in range(sc.gap):
            s1.push(None)
            s2.push(None)
        predictions[name]=torch.cat([s.predict(4-sc.gap) for s in (s1,s2)]).cpu().numpy()
    target=torch.cat([m.target_encode(img(p)) for p in np.split(sc.future[:,3],4)]).cpu().numpy()
    # Complete-history duplicate: even acquired state cannot distinguish identical histories.
    near(predictions['swap'],np.roll(predictions['keep'],N,axis=0),0)
    near(predictions['clear'][:N],predictions['clear'][N:],0)
    num=0
    for name,p in predictions.items():
        row=direct(p,target)
        saved=archive[label+'__'+name]
        near(row[:,:2],saved[:,:2],0)
        near(row[:,2],saved[:,2],8e-7)
        near(p[np.r_[0:32,N:N+32]],archive['raw__'+label+'__'+name],3e-5)
        num+=len(row)
    near(target[np.r_[0:32,N:N+32]],archive['raw__'+label+'__target'],3e-5)
    return num


def guard(m,b,raw,seed):
    dev=b.origin.device
    count=0
    for j in range(COUNT//128):
        for k,(_,past,x4,x5,q) in enumerate(bundle(SEED+j)):
            s=GuardedStream(m,b)
            for x in past:
                s.push(x.to(dev))
            for _ in range(3):
                s.push(None)
            s.push(x4.to(dev))
            idx=slice(128*j,128*j+128)
            near(s.last_reset.cpu().numpy(),raw[seed,k,idx,-1],0)
            assert s.anchor is None
            s.push(x5.to(dev))
            p=s.predict(2)
            act=np.zeros(128,dtype='int64')
            q.step(act)
            err=(p.double()-m.target_encode(q.step(act).to(dev)).double()).square().mean(1)
            near(err.cpu().numpy(),raw[seed,k,idx,2],1.e-9)
            count+=128
    return count


@torch.no_grad()
def run():
    setup()
    check()
    assert get('challenge_lock.json')==protocol()
    main=get('summary.json')
    ext=get('challenge.json')
    assert sha(L)==ext['lock']
    assert sha(HERE/'challenge_rows.npz')==ext['rows']
    with np.load(HERE/'challenge_rows.npz',allow_pickle=False) as data:
        raw=data['per_base']
    assert np.array_equal(raw[:,:,:,2],np.where(raw[:,:,:,-1]==1,raw[:,:,:,1],raw[:,:,:,0]))
    near(raw.mean((0,1,2)),[ext['groups']['mixture'][name] for name in ext['order']])
    counts={'stream_rows':0,'guard_observations':0,'raw_rows':0,'summary_cells':0}
    rows={}
    for i in range(3):
        m,b,_=load(i)
        path=HERE/f'rows_s{i}.npz'
        assert sha(path)==get(f'eval_s{i}.json')['rows_sha256']
        with np.load(path,allow_pickle=False) as archive:
            for label in ('carry4','blind4'):
                counts['stream_rows']+=stream_pair(m,b,label,i,archive)
            for k in archive.files:
                if k.startswith('raw__'):
                    _,task,method=k.split('__')
                    if method not in ('truth','target'):
                        x=direct(archive[k],archive['raw__'+task+'__target'])
                        near(x,archive[task+'__'+method][:32,:3])
                        counts['raw_rows']+=len(x)
                else:
                    rows.setdefault(k,[]).append(archive[k])
        counts['guard_observations']+=guard(m,b,raw,i)
        print('replayed',i,counts)
    for k,val in rows.items():
        task,method=k.split('__')
        reported=main['groups'][task]['all'][method]
        a=np.concatenate(val).mean(0)
        near([*a[:3],np.sqrt(a[3]),1-a[4]/a[5],a[6]],
             [reported[f] for f in ('match','choice','mse','centroid_rmse_px_per_axis','delta_skill','identical')])
        near([v[:,0].mean() for v in val],reported['seed_match'])
        near([v[:,2].mean() for v in val],reported['seed_mse'])
        counts['summary_cells']+=12
    for label,group in main['groups'].items():
        g=group['all']
        for field,(value,lo,hi) in group['bootstrap'].items():
            if '_vs_' in field:
                p,r=field[:-4].split('_vs_')
                near(100*(1-g[p]['mse']/g[r]['mse']),value,1e-8)
            else:
                p,r=field.split('_')
                near(g[p][r],value)
            assert lo<=value<=hi
    ticks=[main['groups']['blind4']['all'][f'tick{j}']['mse'] for j in range(12)]
    print('minimum tick for k4',np.argmin(ticks),'totals',counts)
    save('independent.json',dict(**counts,summary_sha256=sha(HERE/'summary.json'),guard_sha256=sha(HERE/'challenge.json'),
        best_tick_for_k4=int(np.argmin(ticks)),replay='fresh frame-by-frame, targets withheld, exact match and choice; streaming MSE tolerance 8e-7'))


if __name__=='__main__':
    run()
