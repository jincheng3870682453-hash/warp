"""Verify source bindings, replay aggregate gates, and check every retained measurement."""
import json
import numpy as np
import torch
from . import analysis as a, challenge as c, study as s, trial as t, limits as lm
from .audit import HERE,sha,LOG,receipt,files,SOURCES


def arrays(name):
    with np.load(HERE/name,allow_pickle=False) as z:
        out = {k:z[k] for k in z.files}
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def main():
    if not __debug__:
        raise RuntimeError('verification requires Python assertions')
    torch.set_num_threads(4)
    c.check()
    for i in range(3):
        s.load(i,'cpu')
    first,trial,bank = [s.get(name+'.json') for name in ('results','trial','bank')]
    for r,path in [(first,s.LOCK),(trial,t.LOCK),(bank,c.LOCK)]:
        assert r['lock']==sha(path)
    assert not first['both_pass'] and trial['both_pass'] and bank['both_pass']
    for name in ('limits','independent','bank','extra'):
        assert s.get(name+'.json')['data']==sha(HERE/(name+'.npz'))
    assert s.get('extra.json')['stream']==sha(HERE/'demo.py')
    assert s.get('extra.json')['code']==sha(HERE/'extra.py')
    assert s.get('independent.json')['code']==sha(HERE/'independent.py')
    assert s.get('independent.json')['trial']==sha(HERE/'trial.json')
    data = arrays('bank.npz')
    probes = arrays('limits.npz')
    independent = arrays('independent.npz')
    extra = arrays('extra.npz')
    for i,label in enumerate(('test','shift')):
        base = a.loadset(label)
        assert a.calculate(base,51789+i)==first['by_split'][label]
        fn = 'trial_'+label+'.npz'
        assert trial['data'][fn]==sha(HERE/fn)
        rep = arrays(fn)
        assert t.summary(rep,label)==trial['by_split'][label]
        rows = {k:data[label+'_'+k] for k in ('events','short','long')}
        assert c.summary(rows,c.SEEDS[label]+700)==bank['by_split'][label]
        matrix = rows['events'].mean(0)
        draws = a.bootstrap(matrix,37091+i)
        print(label,'event means and exploratory pointwise intervals',
              {k:np.round(a.ci(v),6).tolist() for k,v in zip(c.SWITCH,draws.T)})
        for tag in ('gap12to17','gap40'):
            table = probes[label+'_'+tag]
            ix = lm.FIELDS.index('erased_max_diff')
            assert np.all(table[:,:,ix]==0)
            if tag=='gap40':
                assert np.all(table[:,:,lm.FIELDS.index('normal_max_diff')]==0)
        for name,vals,fields in [('extra',extra[label],'means'),('independent',independent[label+'_centroid'],'raw')]:
            summary = s.get(name+'.json')['by_split'][label][fields]
            for f,value in summary.items():
                np.testing.assert_allclose(value,vals[:,:,t.ev.FIELDS.index(f)].mean(),atol=1.e-12,rtol=0)
        print(label,'recalculated primary gates and numerical checks: PASS',flush=True)
    for p in HERE.glob('*.py'):
        compile(p.read_bytes(),str(p),'exec')
    for line in LOG.read_bytes().splitlines():
        json.loads(line)
    print('files read',len(files()),'sources',len(SOURCES),'log first kind',json.loads(LOG.open('rb').readline())['kind'])
    for p in files()+SOURCES:
        r = receipt(p)
        assert r['bytes']>0 and r['first']
    print('Checked all three locks, checkpoints, arrays, intervals and report inputs.')


if __name__=='__main__':
    main()
