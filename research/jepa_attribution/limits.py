"""Paired prefix intervention and an observationally indistinguishable camera, exploratory."""
import numpy as np
import torch
from . import study as s
from .worlds import Bundle, make, vec
from .model import encode, future, H, HISTORY
from .evaluate import gather, delay
from .analysis import bootstrap, ci
from .audit import sha, HERE

BASES = 512
SEEDS = dict(test=782371, shift=782389)
FIELDS = ['match_mse','mismatch_mse','erase_mse','match_delay','mismatch_delay',
          'erase_delay','changed_at_return','dict_changed','erased_max_diff',
          'normal_max_diff','angle_gap']


def paired(seed, n, shift, long):
    # Draw angles exactly as for E/F, not conditioning on how far the two old fields differ.
    b = make(seed,n,shift)
    a,m,c = b.theta.T
    j = b.j
    k = j+40 if long else b.k
    rng = np.random.default_rng(seed+77)
    t = np.arange(69)[None]
    # Anchor velocity and position at j-1. Integrate both forward AND backward from it.
    v0 = b.speed*np.exp(1j*rng.uniform(-np.pi,np.pi,n))
    p0 = 32+32j+rng.uniform(-2,2,n)+1j*rng.uniform(-2,2,n)
    noise = rng.normal(0,.009 if shift else .002,(n,t.size))
    jit = rng.uniform(*((.12,.21) if shift else (.07,.17)),(n,1))*(
        rng.normal(size=noise.shape)+1j*rng.normal(size=noise.shape))
    idx = np.arange(n)
    def trajectory(old, end):
        angles = np.where(t<j[:,None],old[:,None],np.where(t<k[:,None],m[:,None],end[:,None]))+noise
        v = np.zeros_like(angles,dtype=complex)
        p = np.zeros_like(v)
        v[idx,j-1] = v0
        p[idx,j-1] = p0
        for q in range(int(j.max())-1,0,-1):
            use = q<j
            v[use,q-1] = v[use,q]*np.exp(-1j*angles[use,q])
            p[use,q-1] = p[use,q]-v[use,q]
        for q in range(int(j.min()),t.size):
            use = q>=j
            v[use,q] = v[use,q-1]*np.exp(1j*angles[use,q])
            p[use,q] = p[use,q-1]+v[use,q]
        return p
    # Each future occurs twice: matched and mismatched old law. Keep middle AND noise fixed.
    clean = np.stack([trajectory(a,a),trajectory(c,a),trajectory(c,c),trajectory(a,c)])
    visible = vec(clean+jit[None])
    assert visible.min()>=4 and visible.max()<=59
    for u in (0,2):
        assert np.array_equal(visible[u][t>=j[:,None]-1],visible[u+1][t>=j[:,None]-1])
        assert np.array_equal(clean[u][t>=j[:,None]-1],clean[u+1][t>=j[:,None]-1])
    return Bundle(visible,vec(clean),j,k,b.theta,b.style,b.speed)


def prefix(b, sensor, net, long):
    n = len(b.j)
    x = sensor.stream(b).flatten(0,1)
    k = torch.tensor(b.k,device=x.device)
    y = future(torch.tensor(b.true,device=x.device).flatten(0,1)).double()
    full = net(x)
    off = net(x,'erased')
    z,base,d,scale = encode(x)
    def delta(q,start=0,size=10):
        pairs = gather(q,k.repeat(4)+start,size).unflatten(0,(2,2,n))
        return (pairs[:,0]-pairs[:,1]).abs().flatten(2).amax(2)
    for q in (z[...,:-3],base,d,scale,off):
        assert not delta(q).any(), 'recent context or erased output differs'
    if long:
        assert not delta(x,1-HISTORY,HISTORY).any() and not delta(full).any()
    def scores(out):
        e = (out[:,:-H].double()-y).square().mean((-1,-2))
        return [m.unflatten(0,(2,2,n)) for m in
                (gather(e,k.repeat(4),6).mean(1),delay(e,k.repeat(4)))]
    rows = []
    for v,r in zip(scores(full),scores(off)):
        assert torch.equal(r[:,0],r[:,1])
        rows.extend([v[:,0],v[:,1],r[:,0]])
    rows.extend([(delta(full,size=1)>0).double(),(delta(z[...,-3:],size=1)>0).double(),
                 delta(off),delta(full)])
    cols = [a.mean(0).cpu().numpy() for a in rows]
    return np.column_stack(cols+[np.abs(b.theta[:,0]-b.theta[:,2])])


def hidden(b,sensor,net):
    # B has old physics but every image agrees with D forever in this observation horizon.
    n = len(b.j)
    assert np.array_equal(b.visible[1],b.visible[3])
    x = sensor.stream(b)
    assert torch.equal(x[1],x[3])
    p = net(x.flatten(0,1)).unflatten(0,(6,n)).double()
    assert torch.equal(p[1],p[3])
    j = torch.tensor(b.j,device=p.device)
    y1,y2 = [gather(future(torch.tensor(b.true[i],device=p.device)).double(),j,10) for i in (1,3)]
    out = gather(p[1],j,10)
    def sq(a):
        return a.square().flatten(1).mean(1)
    realized = (sq(out-y1)+sq(out-y2))/2
    floor = sq(y1-y2)/4
    assert (floor>0).all()
    torch.testing.assert_close(realized, floor+sq(out-(y1+y2)/2), rtol=1.e-12,atol=1.e-12)
    return torch.stack([floor,realized],1).cpu().numpy()


def summarize(a,seed):
    r = dict(zip(FIELDS,a.mean(0).T))
    for metric in ('mse','delay'):
        for alt in ('mismatch','erase'):
            r[alt+'_minus_match_'+metric] = r[alt+'_'+metric]-r['match_'+metric]
    b = bootstrap(np.stack(list(r.values()),1),seed)
    return {k:ci(v) for k,v in zip(r,b.T)}


@torch.no_grad()
def main():
    s.setup()
    s.check()
    out, data = {}, {}
    models = [s.load(i)[:2] for i in range(3)]
    for label,seed in SEEDS.items():
        shift = label=='shift'
        results = {}
        for long in (False,True):
            tag = 'gap40' if long else 'gap12to17'
            b = paired(seed,BASES,shift,long)
            # Use only full 512-frame sensor batches. A smaller final GEMM changes rounding.
            assert b.visible.shape[0]*128*b.visible.shape[2] % 512 == 0
            rows = np.stack([np.concatenate([prefix(b.subset(o,o+128),sensor,net,long)
                              for o in range(0,BASES,128)]) for sensor,net in models])
            data[label+'_'+tag] = rows
            results[tag] = summarize(rows,seed+long)
            print(label,tag,{k:np.round(v,6).tolist() for k,v in results[tag].items()
                  if 'minus' in k or 'changed' in k},flush=True)
        b = make(seed+256,BASES,shift,same_after=True)
        h = np.stack([np.concatenate([hidden(b.subset(o,o+128),sensor,net)
                        for o in range(0,BASES,128)]) for sensor,net in models])
        data[label+'_identical'] = h
        results['identical'] = dict(zip(['floor','actual'],h.mean((0,1)).tolist()))
        print(label,'identical: B=D input and output, distinct truth',results['identical'])
        out[label] = results
    s.npz('limits.npz',data)
    s.save('limits.json',dict(parent=sha(s.LOCK),code=sha(HERE/'limits.py'),
           data=sha(HERE/'limits.npz'),n=BASES,fields=FIELDS,seeds=SEEDS,by_split=out))


if __name__=='__main__':
    main()
