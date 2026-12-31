"""Independent NumPy scoring, sensor substitution and a missed episode boundary (post hoc)."""
import numpy as np
import torch
from . import study as s, trial as t, limits as lm, analysis as a
from .audit import HERE,sha
from .anchor import predict
from .worlds import make
from .evaluate import FIELDS


def numpy_score(p,b):
    # A separate scorer, no Torch scoring, no training targets and no event flags at inference.
    n = len(b.j)
    idx = np.arange(n)
    f = p.cpu().numpy().reshape(6,n,46,3,2).astype('d')[:,:,:43]
    y = np.stack([b.true[:,:,h:43+h] for h in [1,2,3]],axis=3).astype('d')
    mse = np.mean((f-y)**2,axis=(3,4))
    j,k = b.j,b.k
    def window(i,time,w=6):
        return mse[i,idx[:,None],time[:,None]+np.arange(w)].mean(1)
    def latency(i,start):
        out = np.full(n,8)
        for lag in range(7,-1,-1):
            ok = np.maximum.reduce([mse[i,idx,start+lag+u] for u in range(3)])<.25
            out[ok] = lag
        return out
    def ident(time):
        diag = []
        for i in [1,2,3]:
            scores = np.array([np.mean((f[i,idx,time]-y[m,idx,time])**2,axis=(1,2)) for m in [1,2,3]])
            match = scores==scores.min(0)
            diag.append(match[i-1]/match.sum(0))
        return np.array(diag)
    z0,z1 = ident(j),ident(j+1)
    return np.column_stack([mse[:,:,8:43].mean((0,2)),mse[0,:,8:43].mean(1),
          window(1,j+1),window(2,j+1),window(3,j+1),window(4,k),window(5,k),
          window(3,j+3,4),window(4,k+3,4),latency(3,j),latency(4,k),
          z0.mean(0),z1.mean(0),*z1,window(1,j+5,4),window(2,j+5,4),window(3,j,1),latency(5,k)])


def control(b,sensor,net,raw):
    x = sensor.stream(b,raw=raw).flatten(0,1)
    return numpy_score(predict(x,net,t.CFG),b)


def unannounced(b,decoy,sensor,net):
    # Identical nine-image prelude in each arm, then the entire long-gap paired episode.
    # Deliberately no reset at the splice. This only tests a missed boundary, not smooth physics.
    warm = sensor.stream(decoy)[0,:,:9]
    x = sensor.stream(b)
    lead = warm[None].expand(4,-1,-1,-1)
    stream = torch.cat((lead,x),2).flatten(0,1)
    p = predict(stream,net,t.CFG).unflatten(0,(4,len(b.k)))[:,:,9:]
    def check(q):
        idx = torch.arange(len(b.k),device=s.D)
        k = torch.tensor(b.k,device=s.D)
        for u in (0,2):
            assert torch.equal(q[u,idx,k],q[u+1,idx,k])
        return [(q[u,idx,k]-q[u+1,idx,k]).abs().max().item() for u in (0,2)]
    return max(check(p))


@torch.no_grad()
def main():
    s.setup()
    t.check()
    r = s.get('trial.json')
    data,stats = {},{}
    models = [s.load(i)[:2] for i in range(3)]
    for label,seed in t.SEEDS.items():
        shift = label=='shift'
        b = make(seed,s.N,shift)
        with np.load(HERE/f'trial_{label}.npz',allow_pickle=False) as z:
            ref = z['agent']
        groups = []
        for raw in (False,True):
            rows = np.stack([np.concatenate([control(b.subset(o,o+128),sensor,net,raw)
                      for o in range(0,s.N,128)]) for sensor,net in models])
            if not raw:
                np.testing.assert_allclose(rows,ref,rtol=1.e-11,atol=1.e-12)
                error = float(np.max(np.abs(rows-ref)))
            groups.append(rows)
        fields = ['overall','return_delay','E','id1','D_id']
        raw = groups[1]
        data[label+'_centroid'] = raw
        comp = a.bootstrap(np.stack([ref[:,:,0].mean(0),raw[:,:,0].mean(0)],1),seed+77)
        gain = a.ci(100*(1-comp[:,1]/comp[:,0]))
        b = lm.paired(t.PROBES[label],t.PAIRS,shift,True)
        decoy = make(seed+831,t.PAIRS,shift)
        missed = max(unannounced(b.subset(o,o+128),decoy.subset(o,o+128),sensor,net)
                     for o in range(0,t.PAIRS,128) for sensor,net in models)
        stats[label] = dict(replay_max_abs=error,raw_vs_JEPA_pct=gain,
                 raw={k:float(raw[:,:,FIELDS.index(k)].mean()) for k in fields},
                 reset_pair_change=r['by_split'][label]['pairs']['gap40']['means']['different_at_k'],
                 prelude_pair_max=missed)
        print(label,stats[label],flush=True)
    s.npz('independent.npz',data)
    s.save('independent.json',dict(trial=sha(HERE/'trial.json'),code=sha(HERE/'independent.py'),
           data=sha(HERE/'independent.npz'),fields=FIELDS,by_split=stats))


if __name__=='__main__':
    main()
