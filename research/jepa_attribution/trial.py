"""Prospective replication with a retained one-angle register. Never replaces results.json."""
import sys
import torch
import numpy as np
from . import study as s, analysis as a, evaluate as ev, limits as lm, reproduce
from .audit import HERE, sha
from .model import future, roll, H
from .worlds import make, assert_histories
from .anchor import estimate, predict, retrieve, Register, WARM

CFG = dict(cut=.2,blend=.42,steady=.07,departure=.55,disagreement=.5)
SEEDS = dict(test=965071,shift=965089)
PROBES = dict(test=965121,shift=965137)
LOCK = HERE/'trial_lock.json'
N = s.N
PAIRS = 512
PAIR_FIELDS = ['matched_delay','exchanged_delay','erased_delay',
               'matched_mse','exchanged_mse','erased_mse','different_at_k']


def protocol():
    return dict(original=sha(s.LOCK),first_run=sha(HERE/'results.json'),diagnostic=sha(HERE/'limits.json'),
        code={p:sha(HERE/p) for p in ['trial.py','limits.py','reproduce.py','anchor.py','audit.py']},
        inputs={p.name:sha(p) for i in range(3) for p in (s.model_path(i),HERE/f'train_s{i}.json')},
        chosen_after='Prior test and shift seen; probe seed 82173, 256 bases, both regimes, s0, including clean metrics. No retraining.',
        change='Replace rolling dictionary with a single first-window angular fit; causal suffix-based retrieval on erased net. No ground truth, arm or timestamp as model input. Stable warm-up assumed.',
        config=CFG,seeds=SEEDS,paired_seeds=PROBES,bases=N,pairs=PAIRS,models=[0,1,2],
        primary='Repeat all original gates on both fresh splits; erased = same net without register. Also require 95% lower overall gain >0 against periodic refresh and original rolling net on each split.',
        paired='Require paired lower bounds >0 for both delay and MSE savings vs exchanged prefix AND vs erased, on both splits at both 12..17 and 40. Same recent and future observations, all four combinations of initial and final angles. One row per base, mean both futures and three models before 10000 bootstrap draws.',
        descriptive='F delay, censor rates, id1 comparisons, no-departure and no-brake controls; no additional claims.',
        scope='New synthetic bases, NOT a new physical law. Uses engineered angular prior and episode reset; learned visual readout fixed. No evidence of self-assigned causes, consolidation or unlimited memory.')


def check():
    s.check()
    if s.get(LOCK.name)!=protocol():
        raise RuntimeError('follow-up binding changed')


def refresh(x,off):
    # Same mechanism and state size, but replace the angle every nine codes.
    out = off.clone()
    for end in range(WARM,x.shape[1]+1,WARM):
        angle = estimate(x[:,end-WARM:end])
        p = retrieve(x,off,angle,**CFG)
        out[:,end-1:end+WARM-1] = p[:,end-1:end+WARM-1]
    return out


def outputs(x,net,plain,settings):
    out = ev.outputs(x,net,plain,settings)
    out['rolling'] = out.pop('agent')
    off = out['erased']
    theta = estimate(x)
    out['agent'] = retrieve(x,off,theta,**CFG)
    out['refresh'] = refresh(x,off)
    out['always'] = retrieve(x,off,theta,**(CFG|dict(steady=CFG['blend'])))
    out['no_brake'] = retrieve(x,off,theta,**(CFG|dict(disagreement=1.e6)))
    # A diagnostic donor only. Not an ordinary forecaster.
    out['alien'] = retrieve(x,off,theta.roll(1),**CFG)
    return out


def invariants(sensor,net):
    b = lm.paired(741103,128,True,True)
    x = sensor.stream(b)[0,:16]
    p = predict(x,net,CFG)
    for end in (3,8,9,12,13,20,50,60):
        torch.testing.assert_close(p[:,:end],predict(x[:,:end],net,CFG),rtol=0,atol=5.e-5)
    stream = Register(net,CFG)
    each = torch.stack([stream.push(v) for v in x.unbind(1)],1)
    assert stream.x.shape[1]==13
    error = (each-p).abs().max().item()
    assert error<5.e-5,error
    assert torch.equal(stream.theta,estimate(x))
    print('stream-packet maximum delta',error,flush=True)


def run(b,model):
    sensor,net,plain,settings = model
    groups = {}
    for start in range(0,N,128):
        t = b.subset(start,start+128)
        x = sensor.stream(t).flatten(0,1)
        pred = outputs(x,net,plain,settings)
        j,k = (torch.tensor(v,device=s.D) for v in (t.j,t.k))
        y = future(torch.tensor(t.true,device=s.D).flatten(0,1))
        v = x-ev.lag(x,1)
        phi = ev.gather(ev.turn(v),j.repeat(6)-8,8).mean(1,keepdim=True)
        pred['lock_old'] = ev.forecast(x,v,phi.expand(-1,x.size(1)))
        pp = pred['agent'].unflatten(0,(6,128))
        time = torch.arange(x.shape[1],device=s.D)
        for i in (1,2):
            ix = time<=j[:,None]
            assert torch.equal(pp[i][ix],pp[3][ix])
        for name,p in pred.items():
            z,c = ev.score(p,y,j,k,strict=(name!='alien'))
            assert np.isfinite(z).all()
            groups.setdefault(name,[]).append(z)
            if name=='agent':
                groups.setdefault('confusion',[]).append(c)
    return {name:np.concatenate(v) for name,v in groups.items()}


def contrast(b,model):
    sensor,net = model[:2]
    x = sensor.stream(b).flatten(0,1)
    off = net(x,'erased')
    pred = retrieve(x,off,estimate(x),**CFG)
    y = future(torch.tensor(b.true,device=s.D).flatten(0,1)).double()
    k = torch.tensor(b.k,device=s.D).repeat(4)
    n = len(b.k)
    def pair(q):
        return q.unflatten(0,(2,2,n))
    for q,start,num in [(x,k-12,22),(off,k,10),(y,k,10)]:
        win = pair(ev.gather(q,start,num))
        assert torch.equal(win[:,0],win[:,1])
    def scores(p):
        e = (p[:,:-H].double()-y).square().mean((-1,-2))
        return (pair(ev.delay(e,k)),pair(ev.gather(e,k,6).mean(1)))
    rows = []
    for u,v in zip(scores(pred),scores(off)):
        assert torch.equal(v[:,0],v[:,1])
        rows.extend([u[:,0],u[:,1],v[:,0]])
    forecasts = pair(ev.gather(pred,k))
    rows.append((forecasts[:,0]-forecasts[:,1]).abs().flatten(2).amax(-1).gt(0).double())
    return torch.stack(rows,-1).mean(0).cpu().numpy()


def pair_stats(x,seed):
    cols = dict(zip(PAIR_FIELDS,x.mean(0).T))
    contrasts = {}
    for other in ('exchanged','erased'):
        for f in ('delay','mse'):
            contrasts[other+'_minus_matched_'+f] = cols[other+'_'+f]-cols['matched_'+f]
    z = a.bootstrap(np.stack(list(contrasts.values()),1),seed)
    cis = {name:a.ci(v) for name,v in zip(contrasts,z.T)}
    return dict(means={k:float(v.mean()) for k,v in cols.items()},ci=cis,
                passed=all(v[1]>0 for v in cis.values()))


def summary(data,label):
    g = {k:v for k,v in data.items() if not k.startswith('gap')}
    r = a.calculate(g,SEEDS[label]+50)
    r['censor8'] = {k:{f:float((v[:,:,ev.FIELDS.index(f)]==8).mean())
                for f in ['first_delay','return_delay','fresh_delay']}
                for k,v in g.items() if k in ('agent','erased','refresh','rolling')}
    r['pairs'] = {tag:pair_stats(data[tag],PROBES[label]+i)
                  for i,tag in enumerate(['gap12to17','gap40'])}
    r['additional'] = {k:r['agent_vs_overall_pct'][k][1]>0 for k in ['refresh','rolling']}
    r['all_pass'] = (r['passed'] and all(r['additional'].values())
                     and all(x['passed'] for x in r['pairs'].values()))
    return r


@torch.no_grad()
def main(job):
    s.setup()
    reproduce.install()
    if job in ('lock','check'):
        for i in range(3):
            invariants(*s.load(i)[:2])
        if job=='lock':
            s.save(LOCK.name,protocol())
        check()
        return
    check()
    if job!='run':
        raise ValueError(job)
    models = [s.load(i) for i in range(3)]
    out,hashes = {},{}
    for label,seed in SEEDS.items():
        shift = label=='shift'
        b = make(seed,N,shift)
        assert assert_histories(b)==N
        rows = [run(b,m) for m in models]
        data = {key:np.stack([r[key] for r in rows]) for key in rows[0]}
        for long,tag in [(False,'gap12to17'),(True,'gap40')]:
            t = lm.paired(PROBES[label],PAIRS,shift,long)
            data[tag] = np.stack([np.concatenate([contrast(t.subset(o,o+128),m)
                        for o in range(0,PAIRS,128)]) for m in models])
        path = 'trial_'+label+'.npz'
        s.npz(path,data)
        hashes[path] = sha(HERE/path)
        r = out[label] = summary(data,label)
        print(label,r['gates'],r['additional'],'passed',r['all_pass'],flush=True)
        for tag,v in r['pairs'].items():
            print(tag,v['passed'],v['ci'])
        print('overall',r['agent_vs_overall_pct'])
        print('comparisons',r['comparisons'])
    s.save('trial.json',dict(lock=sha(LOCK),both_pass=all(x['all_pass'] for x in out.values()),
           data=hashes,fields=ev.FIELDS,pair_fields=PAIR_FIELDS,by_split=out))


if __name__=='__main__':
    main(*sys.argv[1:])
